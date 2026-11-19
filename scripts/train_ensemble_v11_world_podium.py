"""WORLD TOP-3 PUSH PIPELINE (FEATURE SET V11 - BANKING BUFFER & DUAL-DEPTH BOOSTING)
5-Fold Stratified Cross-Validation:
- CatBoost Depth=6 (3-Seed: 42, 100, 2024, L2=4.0)
- CatBoost Depth=5 (3-Seed: 42, 100, 2024, L2=8.0)
- LightGBM v11 (num_leaves=45, L2=8.0)
- XGBoost v11 (max_depth=5, L2=8.0)
- Global Multi-Generation Optimization (v5 + v9 + v10 + v11) with Cross-Fitted Platt Calibration
"""
import time
import json
import hashlib
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

import catboost as cb_lib
from catboost import CatBoostClassifier
import lightgbm as lgb
from lightgbm import LGBMClassifier
import xgboost as xgb
from xgboost import XGBClassifier

import sys
ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
sys.path.insert(0, str(ROOT))
from src.features_v11 import create_features_v11


CLIP = 1e-6

def sha(fp: Path) -> str:
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def proxy(ll, auc):
    return 0.6 * (1.0 - ll / 0.595) + 0.4 * auc

def evaluate_metrics(y_true, pred):
    p = np.clip(pred, CLIP, 1.0 - CLIP)
    ll = log_loss(y_true, p)
    auc = roc_auc_score(y_true, pred)
    return ll, auc


def main():
    t_start = time.time()
    print("=" * 75)
    print(" WORLD TOP-3 PUSH PIPELINE (FEATURE SET V11 - BANKING BUFFER & DUAL-DEPTH) ")
    print(" CatBoost Depth=6 (3-Seed) + CatBoost Depth=5 (3-Seed) + LightGBM + XGBoost ")
    print("=" * 75)
    
    # [1/5] Load Raw Data & Compute Features v11
    print("\n[1/5] Loading Raw Data & Generating Feature Set v11...", flush=True)
    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    
    id_col = "ID"
    target_col = "liquidity_stress_next_30d"
    y_true = train_df[target_col].values
    test_ids = test_df[id_col].values
    
    full_df = pd.concat([train_df.drop(columns=[target_col]), test_df], ignore_index=True)
    
    t0 = time.time()
    train_v11 = create_features_v11(train_df, ref_df=full_df)
    test_v11 = create_features_v11(test_df, ref_df=full_df)
    print(f"Features computed in {time.time()-t0:.1f}s. Total columns: {train_v11.shape[1]}", flush=True)
    
    cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
    feature_cols = [c for c in train_v11.columns if c not in (id_col, target_col)]
    print(f"Total modeling features: {len(feature_cols)}", flush=True)
    
    # CatBoost features
    X_cb = train_v11[feature_cols].copy()
    Xt_cb = test_v11[feature_cols].copy()
    for c in cats:
        X_cb[c] = X_cb[c].astype(str).fillna("missing")
        Xt_cb[c] = Xt_cb[c].astype(str).fillna("missing")
        
    # LightGBM & XGBoost features
    X_cat = train_v11[feature_cols].copy()
    Xt_cat = test_v11[feature_cols].copy()
    for c in cats:
        cat_dtype = pd.Categorical(full_df[c] if c in full_df.columns else train_v11[c]).categories
        X_cat[c] = pd.Categorical(X_cat[c], categories=cat_dtype)
        Xt_cat[c] = pd.Categorical(Xt_cat[c], categories=cat_dtype)
        
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Models to train:
    # 1. CatBoost Depth=6 (Seeds 42, 100, 2024, L2=4.0)
    # 2. CatBoost Depth=5 (Seeds 42, 100, 2024, L2=8.0)
    # 3. LightGBM v11
    # 4. XGBoost v11
    cb_seeds = [42, 100, 2024]
    oof_cb_d6_seeds = {s: np.zeros(len(y_true)) for s in cb_seeds}
    test_cb_d6_seeds = {s: np.zeros(len(test_df)) for s in cb_seeds}
    
    oof_cb_d5_seeds = {s: np.zeros(len(y_true)) for s in cb_seeds}
    test_cb_d5_seeds = {s: np.zeros(len(test_df)) for s in cb_seeds}
    
    oof_lgb = np.zeros(len(y_true)); test_lgb = np.zeros(len(test_df))
    oof_xgb = np.zeros(len(y_true)); test_xgb = np.zeros(len(test_df))
    
    print("\n[2/5] Training 5-Fold Stratified CV Models...", flush=True)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_cat, y_true)):
        f_num = fold + 1
        print(f"\n--- Fold {f_num} / {n_splits} ---", flush=True)
        y_tr, y_va = y_true[trn_idx], y_true[val_idx]
        
        # 1. CatBoost Depth=6 across 3 seeds (L2=4.0)
        for s in cb_seeds:
            t_m = time.time()
            cb_d6 = CatBoostClassifier(
                iterations=1600,
                learning_rate=0.035,
                depth=6,
                l2_leaf_reg=4.0,
                subsample=0.8,
                loss_function='Logloss',
                eval_metric='Logloss',
                early_stopping_rounds=80,
                random_seed=s + fold * 11,
                thread_count=3,
                verbose=False
            )
            cb_d6.fit(X_cb.iloc[trn_idx], y_tr, eval_set=(X_cb.iloc[val_idx], y_va), cat_features=cats, use_best_model=True)
            pred = cb_d6.predict_proba(X_cb.iloc[val_idx])[:, 1]
            oof_cb_d6_seeds[s][val_idx] = pred
            test_cb_d6_seeds[s] += cb_d6.predict_proba(Xt_cb)[:, 1] / n_splits
            ll, auc = evaluate_metrics(y_va, pred)
            print(f"  CB D6 S{s:4d} Fold {f_num}: LogLoss {ll:.5f} | AUC {auc:.5f} | Proxy {proxy(ll, auc):.5f} | Iter {cb_d6.get_best_iteration()} ({time.time()-t_m:.1f}s)", flush=True)

        # 2. CatBoost Depth=5 across 3 seeds (L2=8.0)
        for s in cb_seeds:
            t_m = time.time()
            cb_d5 = CatBoostClassifier(
                iterations=1600,
                learning_rate=0.035,
                depth=5,
                l2_leaf_reg=8.0,
                subsample=0.8,
                loss_function='Logloss',
                eval_metric='Logloss',
                early_stopping_rounds=80,
                random_seed=s + fold * 13,
                thread_count=3,
                verbose=False
            )
            cb_d5.fit(X_cb.iloc[trn_idx], y_tr, eval_set=(X_cb.iloc[val_idx], y_va), cat_features=cats, use_best_model=True)
            pred = cb_d5.predict_proba(X_cb.iloc[val_idx])[:, 1]
            oof_cb_d5_seeds[s][val_idx] = pred
            test_cb_d5_seeds[s] += cb_d5.predict_proba(Xt_cb)[:, 1] / n_splits
            ll, auc = evaluate_metrics(y_va, pred)
            print(f"  CB D5 S{s:4d} Fold {f_num}: LogLoss {ll:.5f} | AUC {auc:.5f} | Proxy {proxy(ll, auc):.5f} | Iter {cb_d5.get_best_iteration()} ({time.time()-t_m:.1f}s)", flush=True)

        # 3. LightGBM v11
        t_m = time.time()
        lgb_model = LGBMClassifier(
            n_estimators=1600,
            learning_rate=0.035,
            num_leaves=45,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=2.0,
            reg_lambda=8.0,
            random_state=42 + fold * 17,
            n_jobs=3,
            verbose=-1
        )
        lgb_model.fit(
            X_cat.iloc[trn_idx], y_tr,
            eval_set=[(X_cat.iloc[val_idx], y_va)],
            callbacks=[lgb.early_stopping(80, verbose=False)]
        )
        pred_lgb = lgb_model.predict_proba(X_cat.iloc[val_idx])[:, 1]
        oof_lgb[val_idx] = pred_lgb
        test_lgb += lgb_model.predict_proba(Xt_cat)[:, 1] / n_splits
        ll, auc = evaluate_metrics(y_va, pred_lgb)
        print(f"  LightGBM    Fold {f_num}: LogLoss {ll:.5f} | AUC {auc:.5f} | Proxy {proxy(ll, auc):.5f} | Iter {lgb_model.best_iteration_} ({time.time()-t_m:.1f}s)", flush=True)

        # 4. XGBoost v11
        t_m = time.time()
        xgb_model = XGBClassifier(
            n_estimators=1600,
            learning_rate=0.035,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=2.0,
            reg_lambda=8.0,
            enable_categorical=True,
            early_stopping_rounds=80,
            random_state=42 + fold * 23,
            n_jobs=3,
            tree_method="hist",
            eval_metric="logloss"
        )
        xgb_model.fit(
            X_cat.iloc[trn_idx], y_tr,
            eval_set=[(X_cat.iloc[val_idx], y_va)],
            verbose=False
        )
        pred_xgb = xgb_model.predict_proba(X_cat.iloc[val_idx])[:, 1]
        oof_xgb[val_idx] = pred_xgb
        test_xgb += xgb_model.predict_proba(Xt_cat)[:, 1] / n_splits
        ll, auc = evaluate_metrics(y_va, pred_xgb)
        print(f"  XGBoost     Fold {f_num}: LogLoss {ll:.5f} | AUC {auc:.5f} | Proxy {proxy(ll, auc):.5f} | Iter {xgb_model.best_iteration} ({time.time()-t_m:.1f}s)", flush=True)

    # -------------------------------------------------------------
    # [3/5] Combine Seeds & Save OOF Arrays
    # -------------------------------------------------------------
    print("\n[3/5] Evaluating Multi-Seed Aggregates & Baseline Ensembles...", flush=True)
    oof_cb_d6 = sum(oof_cb_d6_seeds.values()) / len(cb_seeds)
    test_cb_d6 = sum(test_cb_d6_seeds.values()) / len(cb_seeds)
    
    oof_cb_d5 = sum(oof_cb_d5_seeds.values()) / len(cb_seeds)
    test_cb_d5 = sum(test_cb_d5_seeds.values()) / len(cb_seeds)
    
    oof_dir = ROOT / "oof_v11"
    oof_dir.mkdir(exist_ok=True)
    np.save(oof_dir / "oof_cb_d6.npy", oof_cb_d6); np.save(oof_dir / "test_cb_d6.npy", test_cb_d6)
    np.save(oof_dir / "oof_cb_d5.npy", oof_cb_d5); np.save(oof_dir / "test_cb_d5.npy", test_cb_d5)
    np.save(oof_dir / "oof_lgb.npy", oof_lgb); np.save(oof_dir / "test_lgb.npy", test_lgb)
    np.save(oof_dir / "oof_xgb.npy", oof_xgb); np.save(oof_dir / "test_xgb.npy", test_xgb)
    
    for name, oof in [
        ("CatBoost D6 3-Seed", oof_cb_d6),
        ("CatBoost D5 3-Seed", oof_cb_d5),
        ("LightGBM v11", oof_lgb),
        ("XGBoost v11", oof_xgb)
    ]:
        ll, auc = evaluate_metrics(y_true, oof)
        print(f"  {name:20s} -> LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy Score: {proxy(ll, auc):.5f}", flush=True)

    # -------------------------------------------------------------
    # [4/5] Global Multi-Generation Champion Optimization
    # (v5_cb, v9_cb_multi, v10_cb_3seed, v11_cb_d6, v11_cb_d5, v11_lgb, v11_xgb)
    # -------------------------------------------------------------
    print("\n[4/5] Solving Global Champion Super-Ensemble Optimization...", flush=True)
    oof_v5_cb = np.load(ROOT / "oof_v5/oof_cb.npy"); test_v5_cb = np.load(ROOT / "oof_v5/test_cb.npy")
    oof_v9_cb = np.load(ROOT / "oof_v9/oof_cb_avg.npy"); test_v9_cb = np.load(ROOT / "oof_v9/test_cb_avg.npy")
    oof_v10_cb = np.load(ROOT / "oof_v10/oof_cb_3seed.npy"); test_v10_cb = np.load(ROOT / "oof_v10/test_cb_3seed.npy")
    
    master_oofs = [oof_v5_cb, oof_v9_cb, oof_v10_cb, oof_cb_d6, oof_cb_d5, oof_lgb, oof_xgb]
    master_tests = [test_v5_cb, test_v9_cb, test_v10_cb, test_cb_d6, test_cb_d5, test_lgb, test_xgb]
    master_names = ["v5_cb", "v9_cb_multi", "v10_cb_3seed", "v11_cb_d6", "v11_cb_d5", "v11_lgb", "v11_xgb"]
    
    def obj_master(w):
        w = np.maximum(0, w)
        if w.sum() == 0:
            return 999.0
        w = w / w.sum()
        p = sum(w[i] * master_oofs[i] for i in range(len(w)))
        p_clip = np.clip(p, CLIP, 1.0 - CLIP)
        return log_loss(y_true, p_clip)
        
    init_w = np.array([0.05, 0.20, 0.25, 0.30, 0.10, 0.05, 0.05])
    res_m = minimize(obj_master, init_w, bounds=[(0, 1)] * len(init_w), method="SLSQP")
    w_m = np.maximum(0, res_m.x)
    w_m /= w_m.sum()
    
    print("\nWorld Top-3 Super-Ensemble Optimal Weights:")
    for name, w in zip(master_names, w_m):
        print(f"  {name:15s}: {w:6.4f} ({w*100:5.1f}%)")
        
    oof_master = sum(w_m[i] * master_oofs[i] for i in range(len(w_m)))
    test_master = sum(w_m[i] * master_tests[i] for i in range(len(w_m)))
    
    # Cross-fitted Platt Calibration
    cf_master = np.zeros(len(y_true))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(oof_master, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_master[tr])[:, None], y_true[tr])
        cf_master[va] = c.predict_proba(logit(oof_master[va])[:, None])[:, 1]
        
    cal_m = LogisticRegression(C=1e6).fit(logit(oof_master)[:, None], y_true)
    test_master_cal = np.clip(cal_m.predict_proba(logit(test_master)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_m_cal, auc_m_cal = evaluate_metrics(y_true, cf_master)
    score_master = proxy(ll_m_cal, auc_m_cal)
    print(f"\nWorld Top-3 Calibrated Super-Ensemble -> LogLoss: {ll_m_cal:.5f} | ROC-AUC: {auc_m_cal:.5f} | Proxy Score: {score_master:.5f}", flush=True)

    # -------------------------------------------------------------
    # [5/5] Export Submissions
    # -------------------------------------------------------------
    print("\n[5/5] Exporting Submissions & Provenance Metadata...", flush=True)
    
    common_meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "script_sha256": sha(__file__),
        "features_sha256": sha(ROOT / "src/features_v11.py"),
        "train_sha256": sha(ROOT / "data/raw/Train.csv"),
        "test_sha256": sha(ROOT / "data/raw/Test.csv"),
        "python": platform.python_version(),
        "catboost": cb_lib.__version__,
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
        "n_features": len(feature_cols),
        "total_seconds": round(time.time() - t_start, 1)
    }
    
    # 1. Champion v11 Super-Ensemble
    sub_path_c11 = ROOT / "submissions/sub_champion_v11_super_ensemble.csv"
    sub_c11 = pd.DataFrame({"ID": test_ids, "Target": test_master_cal})
    sub_c11.to_csv(sub_path_c11, index=False)
    
    json_c11 = ROOT / "submissions/sub_champion_v11_super_ensemble.csv.json"
    rec_c11 = {
        **common_meta,
        "what": "World Top-3 Push Super-Ensemble (v5 + v9 + v10 + v11 Dual-Depth CatBoost + LGB + XGB) with Platt Calibration",
        "weights": {k: round(float(v), 4) for k, v in zip(master_names, w_m)},
        "oof_logloss_crossfit_calibrated": round(float(ll_m_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_m_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_master), 5),
        "file_sha256": sha(sub_path_c11),
        "target_mean": round(float(test_master_cal.mean()), 5),
        "target_min": round(float(test_master_cal.min()), 6),
        "target_max": round(float(test_master_cal.max()), 6)
    }
    json_c11.write_text(json.dumps(rec_c11, indent=2))
    print(f"Saved: {sub_path_c11.name} (Proxy: {score_master:.5f})")
    
    # 2. World Top-3 Anchor Blend (75% v11 Super-Ensemble + 25% Proven LB Best kbHRDqCt: 0.739195)
    s_best_lb = pd.read_csv(ROOT / "submissions/sub_champion_v10_super_ensemble.csv")["Target"].values
    p_anchor = 0.75 * test_master_cal + 0.25 * s_best_lb
    
    sub_path_anc = ROOT / "submissions/sub_world_top3_v11_anchor_blend.csv"
    sub_anc = pd.DataFrame({"ID": test_ids, "Target": p_anchor})
    sub_anc.to_csv(sub_path_anc, index=False)
    
    json_anc = ROOT / "submissions/sub_world_top3_v11_anchor_blend.csv.json"
    rec_anc = {
        **common_meta,
        "what": "World Top-3 Anchor Blend: 75% v11 Super-Ensemble + 25% Proven LB Best (kbHRDqCt: 0.739195)",
        "file_sha256": sha(sub_path_anc),
        "target_mean": round(float(p_anchor.mean()), 5),
        "target_min": round(float(p_anchor.min()), 6),
        "target_max": round(float(p_anchor.max()), 6)
    }
    json_anc.write_text(json.dumps(rec_anc, indent=2))
    print(f"Saved: {sub_path_anc.name}")
    
    print("\n" + "=" * 75)
    print(f" PIPELINE COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)")
    print("=" * 75)

if __name__ == "__main__":
    main()
