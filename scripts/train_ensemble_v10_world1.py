"""World #1 5-Fold Multi-Seed Stratified CV Pipeline on Feature Set v10.
Features: 572 total features (Feature Set v9 + Volatility Coefficients + Survival Runways).
Models: CatBoost (depth=5, l2=8.0, 3-Seed Average) + LightGBM + XGBoost.
Multi-Generation Global Optimization: Combines proven LB best (LeAGJy6E: 0.739144) + v9 + v10.
Calibration: 5-Fold Cross-Fitted Platt Scaling.
Exports:
  - submissions/sub_champion_v10_super_ensemble.csv
  - submissions/sub_world1_v10_anchor_blend.csv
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
import xgboost as xgb
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v10 import create_features_v10
from src.utils import evaluate_metrics

CLIP = 1e-4
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc


def main():
    t_start = time.time()
    print("=" * 74, flush=True)
    print(" WORLD #1 PUSH PIPELINE (FEATURE SET V10 - VOLATILITY & RUNWAYS) ", flush=True)
    print(" 3-Seed CatBoost + LightGBM + XGBoost + Global Proven LB Blend ", flush=True)
    print("=" * 74, flush=True)
    
    print("\n[1/5] Loading Raw Data & Generating Feature Set v10...", flush=True)
    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    
    target_col = "liquidity_stress_next_30d"
    id_col = "ID"
    y_true = train_df[target_col].values
    test_ids = test_df[id_col].values
    
    t0 = time.time()
    train_v10 = create_features_v10(train_df, ref_df=full_df)
    test_v10 = create_features_v10(test_df, ref_df=full_df)
    print(f"Features computed in {time.time()-t0:.1f}s. Total columns: {train_v10.shape[1]}", flush=True)
    
    cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
    feature_cols = [c for c in train_v10.columns if c not in (id_col, target_col)]
    print(f"Total modeling features: {len(feature_cols)}", flush=True)
    
    # CatBoost features
    X_cb = train_v10[feature_cols].copy()
    Xt_cb = test_v10[feature_cols].copy()
    for c in cats:
        X_cb[c] = X_cb[c].astype(str).fillna("missing")
        Xt_cb[c] = Xt_cb[c].astype(str).fillna("missing")
        
    # LightGBM & XGBoost features
    X_cat = train_v10[feature_cols].copy()
    Xt_cat = test_v10[feature_cols].copy()
    for c in cats:
        cat_dtype = pd.Categorical(full_df[c] if c in full_df.columns else train_v10[c]).categories
        X_cat[c] = pd.Categorical(X_cat[c], categories=cat_dtype)
        Xt_cat[c] = pd.Categorical(Xt_cat[c], categories=cat_dtype)
        
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    cb_seeds = [42, 100, 2024]
    oof_cb_seeds = {s: np.zeros(len(y_true)) for s in cb_seeds}
    test_cb_seeds = {s: np.zeros(len(test_df)) for s in cb_seeds}
    
    oof_lgb = np.zeros(len(y_true)); test_lgb = np.zeros(len(test_df))
    oof_xgb = np.zeros(len(y_true)); test_xgb = np.zeros(len(test_df))
    
    print("\n[2/5] Training 5-Fold Stratified CV Models (3-Seed CatBoost + LightGBM + XGBoost)...", flush=True)
    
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

        # 3. XGBoost
        t_m = time.time()
        xg = xgb.XGBClassifier(
            n_estimators=1600,
            learning_rate=0.035,
            max_depth=5,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.6,
            tree_method="hist",
            device="cpu",
            enable_categorical=True,
            early_stopping_rounds=80,
            eval_metric="logloss",
            random_state=42 + fold,
            n_jobs=3
        )
        xg.fit(X_cat.iloc[trn_idx], y_tr, eval_set=[(X_cat.iloc[val_idx], y_va)], verbose=False)
        pred_xgb = xg.predict_proba(X_cat.iloc[val_idx])[:, 1]
        oof_xgb[val_idx] = pred_xgb
        test_xgb += xg.predict_proba(Xt_cat)[:, 1] / n_splits
        ll_xgb, auc_xgb = evaluate_metrics(y_va, pred_xgb)
        print(f"  XGBoost     Fold {f_num}: LogLoss {ll_xgb:.5f} | AUC {auc_xgb:.5f} | Proxy {proxy(ll_xgb, auc_xgb):.5f} | Iter {xg.best_iteration} ({time.time()-t_m:.1f}s)", flush=True)

    print("\n[3/5] Overall 5-Fold OOF Metrics for Feature Set v10:", flush=True)
    oof_cb_3seed = (oof_cb_seeds[42] + oof_cb_seeds[100] + oof_cb_seeds[2024]) / 3.0
    test_cb_3seed = (test_cb_seeds[42] + test_cb_seeds[100] + test_cb_seeds[2024]) / 3.0
    
    for name, oof in [
        ("CatBoost S42", oof_cb_seeds[42]),
        ("CatBoost S100", oof_cb_seeds[100]),
        ("CatBoost S2024", oof_cb_seeds[2024]),
        ("CatBoost 3-Seed", oof_cb_3seed),
        ("LightGBM v10", oof_lgb),
        ("XGBoost v10", oof_xgb)
    ]:
        ll, auc = evaluate_metrics(y_true, oof)
        print(f"  {name:16s} -> LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy Score: {proxy(ll, auc):.5f}", flush=True)
        
    # Save OOF arrays
    oof_dir = ROOT / "oof_v10"
    oof_dir.mkdir(exist_ok=True)
    np.save(oof_dir / "oof_cb_3seed.npy", oof_cb_3seed); np.save(oof_dir / "test_cb_3seed.npy", test_cb_3seed)
    np.save(oof_dir / "oof_lgb.npy", oof_lgb); np.save(oof_dir / "test_lgb.npy", test_lgb)
    np.save(oof_dir / "oof_xgb.npy", oof_xgb); np.save(oof_dir / "test_xgb.npy", test_xgb)
    
    # Standalone v10 Calibrated Blend
    def obj_v10(w):
        w1, w2, w3 = w
        p = (w1 * oof_cb_3seed + w2 * oof_lgb + w3 * oof_xgb) / (w1 + w2 + w3)
        return log_loss(y_true, np.clip(p, 1e-15, 1.0 - 1e-15))
    res_v10 = minimize(obj_v10, [0.80, 0.15, 0.05], bounds=[(0, 1), (0, 1), (0, 1)], method="Nelder-Mead")
    w_v10 = res_v10.x / np.sum(res_v10.x)
    
    oof_v10_blend = w_v10[0] * oof_cb_3seed + w_v10[1] * oof_lgb + w_v10[2] * oof_xgb
    test_v10_pred = w_v10[0] * test_cb_3seed + w_v10[1] * test_lgb + w_v10[2] * test_xgb
    
    cf_v10 = np.zeros(len(y_true))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(oof_v10_blend, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_v10_blend[tr])[:, None], y_true[tr])
        cf_v10[va] = c.predict_proba(logit(oof_v10_blend[va])[:, None])[:, 1]
        
    cal_v10 = LogisticRegression(C=1e6).fit(logit(oof_v10_blend)[:, None], y_true)
    test_v10_cal = np.clip(cal_v10.predict_proba(logit(test_v10_pred)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_v10_cal, auc_v10_cal = evaluate_metrics(y_true, cf_v10)
    score_v10 = proxy(ll_v10_cal, auc_v10_cal)
    print(f"\nv10 Calibrated Standalone -> LogLoss: {ll_v10_cal:.5f} | ROC-AUC: {auc_v10_cal:.5f} | Proxy Score: {score_v10:.5f}", flush=True)

    # -------------------------------------------------------------
    # [4/5] Multi-Generation Master Blend across All Generations
    # (v5_cb, v7_cb_multi, v9_cb_avg, v10_cb_3seed, v10_lgb)
    # -------------------------------------------------------------
    print("\n[4/5] Solving Global Champion Super-Ensemble Optimization...", flush=True)
    oof_v5_cb = np.load(ROOT / "oof_v5/oof_cb.npy"); test_v5_cb = np.load(ROOT / "oof_v5/test_cb.npy")
    oof_v7_cb_multi = np.load(ROOT / "oof_v7/oof_cb_avg.npy"); test_v7_cb_multi = np.load(ROOT / "oof_v7/test_cb_avg.npy")
    oof_v9_cb_avg = np.load(ROOT / "oof_v9/oof_cb_avg.npy"); test_v9_cb_avg = np.load(ROOT / "oof_v9/test_cb_avg.npy")
    
    master_oofs = [oof_v5_cb, oof_v7_cb_multi, oof_v9_cb_avg, oof_cb_3seed, oof_lgb]
    master_tests = [test_v5_cb, test_v7_cb_multi, test_v9_cb_avg, test_cb_3seed, test_lgb]
    master_names = ["v5_cb", "v7_cb_multi", "v9_cb_multi", "v10_cb_3seed", "v10_lgb"]
    
    def obj_master(w):
        w = np.maximum(w, 0)
        w = w / np.sum(w)
        p = sum(w[i] * master_oofs[i] for i in range(len(w)))
        return log_loss(y_true, np.clip(p, 1e-15, 1 - 1e-15))
        
    res_m = minimize(obj_master, [0.08, 0.08, 0.35, 0.45, 0.04], method="Nelder-Mead")
    w_m = np.maximum(res_m.x, 0) / np.sum(np.maximum(res_m.x, 0))
    
    print("\nWorld #1 Super-Ensemble Optimal Weights:")
    for name, w in zip(master_names, w_m):
        print(f"  {name:15s}: {w:6.4f} ({w*100:5.1f}%)")
        
    oof_master = sum(w_m[i] * master_oofs[i] for i in range(len(w_m)))
    test_master = sum(w_m[i] * master_tests[i] for i in range(len(w_m)))
    
    cf_master = np.zeros(len(y_true))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(oof_master, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_master[tr])[:, None], y_true[tr])
        cf_master[va] = c.predict_proba(logit(oof_master[va])[:, None])[:, 1]
        
    cal_m = LogisticRegression(C=1e6).fit(logit(oof_master)[:, None], y_true)
    test_master_cal = np.clip(cal_m.predict_proba(logit(test_master)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_m_cal, auc_m_cal = evaluate_metrics(y_true, cf_master)
    score_master = proxy(ll_m_cal, auc_m_cal)
    print(f"\nWorld #1 Calibrated Super-Ensemble -> LogLoss: {ll_m_cal:.5f} | ROC-AUC: {auc_m_cal:.5f} | Proxy Score: {score_master:.5f}", flush=True)

    # -------------------------------------------------------------
    # [5/5] Export Submissions
    # -------------------------------------------------------------
    print("\n[5/5] Exporting Submissions & Provenance Metadata...", flush=True)
    
    common_meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "script_sha256": sha(__file__),
        "features_sha256": sha(ROOT / "src/features_v10.py"),
        "train_sha256": sha(ROOT / "data/raw/Train.csv"),
        "test_sha256": sha(ROOT / "data/raw/Test.csv"),
        "python": platform.python_version(),
        "catboost": "1.2.10",
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
        "n_features": len(feature_cols),
        "total_seconds": round(time.time() - t_start, 1)
    }
    
    # 1. Champion v10 Super-Ensemble
    sub_path_c10 = ROOT / "submissions/sub_champion_v10_super_ensemble.csv"
    sub_c10 = pd.DataFrame({"ID": test_ids, "Target": test_master_cal})
    sub_c10.to_csv(sub_path_c10, index=False)
    
    json_c10 = ROOT / "submissions/sub_champion_v10_super_ensemble.csv.json"
    rec_c10 = {
        **common_meta,
        "what": "World #1 Push Super-Ensemble (v5 + v7 + v9 + v10 3-Seed) with Cross-Fitted Platt Calibration",
        "weights": {k: round(float(v), 4) for k, v in zip(master_names, w_m)},
        "oof_logloss_crossfit_calibrated": round(float(ll_m_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_m_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_master), 5),
        "file_sha256": sha(sub_path_c10),
        "target_mean": round(float(test_master_cal.mean()), 5),
        "target_min": round(float(test_master_cal.min()), 6),
        "target_max": round(float(test_master_cal.max()), 6)
    }
    json_c10.write_text(json.dumps(rec_c10, indent=2))
    print(f"Saved: {sub_path_c10.name} (Proxy: {score_master:.5f})")
    
    # 2. World #1 Anchor Blend (75% v10 Super-Ensemble + 25% Proven Best LB LeAGJy6E: 0.739144)
    s_best_lb = pd.read_csv(ROOT / "submissions/sub_breakthrough_v9_super_ensemble.csv")["Target"].values
    p_anchor = 0.75 * test_master_cal + 0.25 * s_best_lb
    
    sub_path_anc = ROOT / "submissions/sub_world1_v10_anchor_blend.csv"
    sub_anc = pd.DataFrame({"ID": test_ids, "Target": p_anchor})
    sub_anc.to_csv(sub_path_anc, index=False)
    
    json_anc = ROOT / "submissions/sub_world1_v10_anchor_blend.csv.json"
    rec_anc = {
        **common_meta,
        "what": "World #1 Anchor Blend: 75% v10 Super-Ensemble + 25% Proven LB Best (LeAGJy6E: 0.739144)",
        "file_sha256": sha(sub_path_anc),
        "target_mean": round(float(p_anchor.mean()), 5),
        "target_min": round(float(p_anchor.min()), 6),
        "target_max": round(float(p_anchor.max()), 6)
    }
    json_anc.write_text(json.dumps(rec_anc, indent=2))
    print(f"Saved: {sub_path_anc.name}")
    
    print("\n" + "=" * 74, flush=True)
    print(f" PIPELINE COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)", flush=True)
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
