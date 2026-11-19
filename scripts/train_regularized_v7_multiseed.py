"""High-Regularization Multi-Seed 5-Fold Stratified CV Pipeline on Feature Set v7.
Optimal Parameters Discovered:
- CatBoost: depth=5, l2_leaf_reg=8.0, subsample=0.8 (MVS) with 3 random seeds (42, 100, 2024)
- LightGBM: num_leaves=24, min_child_samples=50, reg_lambda=1.0, colsample=0.6, subsample=0.8
- Blending: Global Nelder-Mead optimization combining new regularized models with best historical models (v456 and v7)
- Calibration: Cross-Fitted Platt Scaling
Exports:
  - submissions/sub_regularized_v7_multiseed_calibrated.csv
  - submissions/sub_grand_master_v9_super_ensemble.csv
"""
import os
import sys
import time
import json
import hashlib
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from scipy.optimize import minimize

import lightgbm as lgb
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v7 import create_features_v7
from src.utils import evaluate_metrics

CLIP = 1e-4
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc


def main():
    t_start = time.time()
    print("=" * 74, flush=True)
    print(" HIGH-REGULARIZATION MULTI-SEED PIPELINE (FEATURE SET V7) ", flush=True)
    print(" CatBoost Depth=5 + L2=8.0 + MVS Subsample 0.8 + 3 Seeds Averaging", flush=True)
    print("=" * 74, flush=True)
    
    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    
    target_col = "liquidity_stress_next_30d"
    id_col = "ID"
    y_true = train_df[target_col].values
    test_ids = test_df[id_col].values
    
    t0 = time.time()
    train_v7 = create_features_v7(train_df, ref_df=full_df)
    test_v7 = create_features_v7(test_df, ref_df=full_df)
    print(f"Features computed in {time.time()-t0:.1f}s. Total columns: {train_v7.shape[1]}", flush=True)
    
    cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
    feature_cols = [c for c in train_v7.columns if c not in (id_col, target_col)]
    
    # CatBoost features
    X_cb = train_v7[feature_cols].copy()
    Xt_cb = test_v7[feature_cols].copy()
    for c in cats:
        X_cb[c] = X_cb[c].astype(str).fillna("missing")
        Xt_cb[c] = Xt_cb[c].astype(str).fillna("missing")
        
    # LightGBM features
    X_cat = train_v7[feature_cols].copy()
    Xt_cat = test_v7[feature_cols].copy()
    for c in cats:
        cat_dtype = pd.Categorical(full_df[c] if c in full_df.columns else train_v7[c]).categories
        X_cat[c] = pd.Categorical(X_cat[c], categories=cat_dtype)
        Xt_cat[c] = pd.Categorical(Xt_cat[c], categories=cat_dtype)
        
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # 3 seeds for CatBoost
    cb_seeds = [42, 100, 2024]
    oof_cb_seeds = {s: np.zeros(len(y_true)) for s in cb_seeds}
    test_cb_seeds = {s: np.zeros(len(test_df)) for s in cb_seeds}
    
    oof_lgb = np.zeros(len(y_true))
    test_lgb = np.zeros(len(test_df))
    
    print("\n--- Training 5-Fold Stratified CV with Depth=5 and L2=8.0 ---", flush=True)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_cat, y_true)):
        f_num = fold + 1
        print(f"\n--- Fold {f_num} / {n_splits} ---", flush=True)
        y_tr, y_va = y_true[trn_idx], y_true[val_idx]
        
        # 1. CatBoost across 3 seeds
        for s in cb_seeds:
            t_m = time.time()
            cb = CatBoostClassifier(
                iterations=1600,
                learning_rate=0.035,
                depth=5,
                l2_leaf_reg=8.0,
                subsample=0.8,
                loss_function='Logloss',
                eval_metric='Logloss',
                early_stopping_rounds=80,
                random_seed=s + fold * 11,
                thread_count=3,
                verbose=False
            )
            cb.fit(X_cb.iloc[trn_idx], y_tr, eval_set=(X_cb.iloc[val_idx], y_va), cat_features=cats, use_best_model=True)
            pred = cb.predict_proba(X_cb.iloc[val_idx])[:, 1]
            oof_cb_seeds[s][val_idx] = pred
            test_cb_seeds[s] += cb.predict_proba(Xt_cb)[:, 1] / n_splits
            ll, auc = evaluate_metrics(y_va, pred)
            print(f"  CB Seed {s:4d} Fold {f_num}: LogLoss {ll:.5f} | AUC {auc:.5f} | Proxy {proxy(ll, auc):.5f} | Iter {cb.get_best_iteration()} ({time.time()-t_m:.1f}s)", flush=True)
            
        # 2. LightGBM
        t_m = time.time()
        lgbm = lgb.LGBMClassifier(
            n_estimators=1600,
            learning_rate=0.03,
            num_leaves=24,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42 + fold,
            n_jobs=3,
            verbose=-1
        )
        lgbm.fit(X_cat.iloc[trn_idx], y_tr, eval_set=[(X_cat.iloc[val_idx], y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
        pred_lgb = lgbm.predict_proba(X_cat.iloc[val_idx])[:, 1]
        oof_lgb[val_idx] = pred_lgb
        test_lgb += lgbm.predict_proba(Xt_cat)[:, 1] / n_splits
        ll_lgb, auc_lgb = evaluate_metrics(y_va, pred_lgb)
        print(f"  LightGBM    Fold {f_num}: LogLoss {ll_lgb:.5f} | AUC {auc_lgb:.5f} | Proxy {proxy(ll_lgb, auc_lgb):.5f} | Iter {lgbm.best_iteration_} ({time.time()-t_m:.1f}s)", flush=True)

    # 3-Seed Average for CatBoost
    oof_cb_3seed = (oof_cb_seeds[42] + oof_cb_seeds[100] + oof_cb_seeds[2024]) / 3.0
    test_cb_3seed = (test_cb_seeds[42] + test_cb_seeds[100] + test_cb_seeds[2024]) / 3.0
    
    print("\n--- Overall 5-Fold OOF Metrics for Regularized Models ---", flush=True)
    for name, oof in [
        ("CB Seed 42", oof_cb_seeds[42]),
        ("CB Seed 100", oof_cb_seeds[100]),
        ("CB Seed 2024", oof_cb_seeds[2024]),
        ("CB 3-Seed Avg", oof_cb_3seed),
        ("LightGBM", oof_lgb)
    ]:
        ll, auc = evaluate_metrics(y_true, oof)
        print(f"  {name:15s} -> LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy Score: {proxy(ll, auc):.5f}", flush=True)

    # Save regularized OOF
    reg_dir = ROOT / "oof_reg"
    reg_dir.mkdir(exist_ok=True)
    np.save(reg_dir / "oof_cb_3seed.npy", oof_cb_3seed); np.save(reg_dir / "test_cb_3seed.npy", test_cb_3seed)
    np.save(reg_dir / "oof_lgb.npy", oof_lgb); np.save(reg_dir / "test_lgb.npy", test_lgb)

    # Standalone Regularized Blend
    def obj_reg(w):
        w1, w2 = w
        p = (w1 * oof_cb_3seed + w2 * oof_lgb) / (w1 + w2)
        return log_loss(y_true, np.clip(p, 1e-15, 1.0 - 1e-15))
    res_r = minimize(obj_reg, [0.85, 0.15], bounds=[(0, 1), (0, 1)], method="Nelder-Mead")
    w_r = res_r.x / np.sum(res_r.x)
    oof_reg_blend = w_r[0] * oof_cb_3seed + w_r[1] * oof_lgb
    test_reg_pred = w_r[0] * test_cb_3seed + w_r[1] * test_lgb

    cf_reg = np.zeros(len(y_true))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(oof_reg_blend, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_reg_blend[tr])[:, None], y_true[tr])
        cf_reg[va] = c.predict_proba(logit(oof_reg_blend[va])[:, None])[:, 1]
        
    cal_reg = LogisticRegression(C=1e6).fit(logit(oof_reg_blend)[:, None], y_true)
    test_reg_cal = np.clip(cal_reg.predict_proba(logit(test_reg_pred)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_reg_cal, auc_reg_cal = evaluate_metrics(y_true, cf_reg)
    score_reg = proxy(ll_reg_cal, auc_reg_cal)
    print(f"\nStandalone Regularized -> LogLoss: {ll_reg_cal:.5f} | AUC: {auc_reg_cal:.5f} | Proxy: {score_reg:.5f}", flush=True)

    # -------------------------------------------------------------
    # Multi-Generation Grand Master Blend (v456 + v7 + Regularized v7)
    # -------------------------------------------------------------
    print("\n--- Solving Grand Master Optimization Across Model Generations ---", flush=True)
    oof_v4_cb = np.load(ROOT / "oof_v4/oof_cb.npy"); test_v4_cb = np.load(ROOT / "oof_v4/test_cb.npy")
    oof_v5_cb = np.load(ROOT / "oof_v5/oof_cb.npy"); test_v5_cb = np.load(ROOT / "oof_v5/test_cb.npy")
    oof_v6_cb = np.load(ROOT / "oof_v6/oof_cb.npy"); test_v6_cb = np.load(ROOT / "oof_v6/test_cb.npy")
    oof_v7_cb_multi = np.load(ROOT / "oof_v7/oof_cb_avg.npy"); test_v7_cb_multi = np.load(ROOT / "oof_v7/test_cb_avg.npy")
    
    master_oofs = [oof_v4_cb, oof_v5_cb, oof_v6_cb, oof_v7_cb_multi, oof_cb_3seed, oof_lgb]
    master_tests = [test_v4_cb, test_v5_cb, test_v6_cb, test_v7_cb_multi, test_cb_3seed, test_lgb]
    master_names = ["v4_cb", "v5_cb", "v6_cb", "v7_cb_d6", "v7_cb_d5_reg", "v7_lgb"]
    
    def obj_grand(w):
        w = np.maximum(w, 0)
        w = w / np.sum(w)
        p = sum(w[i] * master_oofs[i] for i in range(len(w)))
        return log_loss(y_true, np.clip(p, 1e-15, 1 - 1e-15))
        
    res_g = minimize(obj_grand, [0.10, 0.15, 0.10, 0.25, 0.35, 0.05], method="Nelder-Mead")
    w_g = np.maximum(res_g.x, 0) / np.sum(np.maximum(res_g.x, 0))
    
    print("\nGrand Master Super-Ensemble Weights:")
    for name, w in zip(master_names, w_g):
        print(f"  {name:16s}: {w:6.4f} ({w*100:5.1f}%)")
        
    oof_grand = sum(w_g[i] * master_oofs[i] for i in range(len(w_g)))
    test_grand = sum(w_g[i] * master_tests[i] for i in range(len(w_g)))
    
    cf_grand = np.zeros(len(y_true))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(oof_grand, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_grand[tr])[:, None], y_true[tr])
        cf_grand[va] = c.predict_proba(logit(oof_grand[va])[:, None])[:, 1]
        
    cal_g = LogisticRegression(C=1e6).fit(logit(oof_grand)[:, None], y_true)
    test_grand_cal = np.clip(cal_g.predict_proba(logit(test_grand)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_g_cal, auc_g_cal = evaluate_metrics(y_true, cf_grand)
    score_grand = proxy(ll_g_cal, auc_g_cal)
    print(f"\nGrand Master Calibrated Super-Ensemble -> LogLoss: {ll_g_cal:.5f} | ROC-AUC: {auc_g_cal:.5f} | Proxy Score: {score_grand:.5f}", flush=True)

    # -------------------------------------------------------------
    # Export Submissions
    # -------------------------------------------------------------
    print("\nExporting Submissions & Provenance Metadata...", flush=True)
    
    common_meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "script_sha256": sha(__file__),
        "features_sha256": sha(ROOT / "src/features_v7.py"),
        "train_sha256": sha(ROOT / "data/raw/Train.csv"),
        "test_sha256": sha(ROOT / "data/raw/Test.csv"),
        "python": platform.python_version(),
        "catboost": "1.2.10",
        "lightgbm": lgb.__version__,
        "n_features": len(feature_cols),
        "total_seconds": round(time.time() - t_start, 1)
    }
    
    # 1. Standalone Regularized v7
    sub_path_reg = ROOT / "submissions/sub_regularized_v7_multiseed_calibrated.csv"
    sub_r = pd.DataFrame({"ID": test_ids, "Target": test_reg_cal})
    sub_r.to_csv(sub_path_reg, index=False)
    
    json_r = ROOT / "submissions/sub_regularized_v7_multiseed_calibrated.csv.json"
    rec_r = {
        **common_meta,
        "what": "High-Regularization CatBoost (depth=5, l2=8.0, 3-Seed) + LightGBM on Feature Set v7",
        "weights": {"cb_3seed": round(float(w_r[0]), 4), "lightgbm": round(float(w_r[1]), 4)},
        "oof_logloss_crossfit_calibrated": round(float(ll_reg_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_reg_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_reg), 5),
        "file_sha256": sha(sub_path_reg),
        "target_mean": round(float(test_reg_cal.mean()), 5),
        "target_min": round(float(test_reg_cal.min()), 6),
        "target_max": round(float(test_reg_cal.max()), 6)
    }
    json_r.write_text(json.dumps(rec_r, indent=2))
    print(f"Saved: {sub_path_reg.name} (Proxy: {score_reg:.5f})")
    
    # 2. Grand Master Super-Ensemble
    sub_path_gm = ROOT / "submissions/sub_grand_master_v9_super_ensemble.csv"
    sub_gm = pd.DataFrame({"ID": test_ids, "Target": test_grand_cal})
    sub_gm.to_csv(sub_path_gm, index=False)
    
    json_gm = ROOT / "submissions/sub_grand_master_v9_super_ensemble.csv.json"
    rec_gm = {
        **common_meta,
        "what": "Grand Master Super-Ensemble (v4 + v5 + v6 + v7 Depth-6 + v7 Depth-5 Regularized 3-Seed) with Cross-Fitted Platt Calibration",
        "weights": {k: round(float(v), 4) for k, v in zip(master_names, w_g)},
        "oof_logloss_crossfit_calibrated": round(float(ll_g_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_g_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_grand), 5),
        "file_sha256": sha(sub_path_gm),
        "target_mean": round(float(test_grand_cal.mean()), 5),
        "target_min": round(float(test_grand_cal.min()), 6),
        "target_max": round(float(test_grand_cal.max()), 6)
    }
    json_gm.write_text(json.dumps(rec_gm, indent=2))
    print(f"Saved: {sub_path_gm.name} (Proxy: {score_grand:.5f})")
    
    print("\n" + "=" * 74, flush=True)
    print(f" PIPELINE COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)", flush=True)
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
