"""Full 5-Fold Stratified Cross-Validation Pipeline on Feature Set v6.
Features: 521 features including 3-month regime change cliffs, cash burn runways, and peer group medians.
Models: CatBoost + LightGBM + XGBoost with 5-fold Stratified CV.
Calibration: Cross-fitted Platt Scaling.
Exports:
  - submissions/sub_ensemble_v6_calibrated.csv
  - submissions/sub_grand_v456_super_ensemble.csv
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
from src.features_v6 import create_features_v6
from src.utils import evaluate_metrics

CLIP = 1e-4
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc


def main():
    t_start = time.time()
    print("=" * 72, flush=True)
    print(" 5-FOLD ENSEMBLE PIPELINE (FEATURE SET V6 - REGIME CHANGE) ", flush=True)
    print("=" * 72, flush=True)
    
    print("\n[1/5] Loading Raw Data & Generating Feature Set v6...", flush=True)
    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    
    target_col = "liquidity_stress_next_30d"
    id_col = "ID"
    y_true = train_df[target_col].values
    test_ids = test_df[id_col].values
    
    t0 = time.time()
    train_v6 = create_features_v6(train_df, ref_df=full_df)
    test_v6 = create_features_v6(test_df, ref_df=full_df)
    print(f"v6 Features computed in {time.time()-t0:.1f}s. Total columns: {train_v6.shape[1]}", flush=True)
    
    cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
    feature_cols = [c for c in train_v6.columns if c not in (id_col, target_col)]
    print(f"Total modeling features: {len(feature_cols)}", flush=True)
    
    # Prepare CatBoost features (string categories)
    X_cb = train_v6[feature_cols].copy()
    Xt_cb = test_v6[feature_cols].copy()
    for c in cats:
        X_cb[c] = X_cb[c].astype(str).fillna("missing")
        Xt_cb[c] = Xt_cb[c].astype(str).fillna("missing")
        
    # Prepare LightGBM & XGBoost features (category dtypes)
    X_cat = train_v6[feature_cols].copy()
    Xt_cat = test_v6[feature_cols].copy()
    for c in cats:
        cat_dtype = pd.Categorical(full_df[c]).categories
        X_cat[c] = pd.Categorical(X_cat[c], categories=cat_dtype)
        Xt_cat[c] = pd.Categorical(Xt_cat[c], categories=cat_dtype)
        
    # -------------------------------------------------------------
    # 5-Fold Stratified Cross-Validation
    # -------------------------------------------------------------
    n_splits = 5
    seed = 42
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_cb = np.zeros(len(y_true))
    test_cb = np.zeros(len(test_df))
    oof_lgb = np.zeros(len(y_true))
    test_lgb = np.zeros(len(test_df))
    oof_xgb = np.zeros(len(y_true))
    test_xgb = np.zeros(len(test_df))
    
    print("\n[2/5] Training 5-Fold Models (CatBoost, LightGBM, XGBoost)...", flush=True)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_cat, y_true)):
        f_num = fold + 1
        print(f"\n--- Fold {f_num} / {n_splits} ---", flush=True)
        y_tr, y_va = y_true[trn_idx], y_true[val_idx]
        
        # 1. CatBoost
        t_m = time.time()
        cb = CatBoostClassifier(
            iterations=1600,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=3.0,
            loss_function='Logloss',
            eval_metric='Logloss',
            early_stopping_rounds=80,
            random_seed=seed + fold,
            thread_count=3,
            verbose=False
        )
        cb.fit(X_cb.iloc[trn_idx], y_tr, eval_set=(X_cb.iloc[val_idx], y_va), cat_features=cats, use_best_model=True)
        pred_cb = cb.predict_proba(X_cb.iloc[val_idx])[:, 1]
        oof_cb[val_idx] = pred_cb
        test_cb += cb.predict_proba(Xt_cb)[:, 1] / n_splits
        ll_cb, auc_cb = evaluate_metrics(y_va, pred_cb)
        print(f"  CatBoost Fold {f_num}: LogLoss {ll_cb:.5f} | ROC-AUC {auc_cb:.5f} | Proxy {proxy(ll_cb, auc_cb):.5f} | Iter {cb.get_best_iteration()} ({time.time()-t_m:.1f}s)", flush=True)
        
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
            random_state=seed + fold,
            n_jobs=3,
            verbose=-1
        )
        lgbm.fit(X_cat.iloc[trn_idx], y_tr, eval_set=[(X_cat.iloc[val_idx], y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
        pred_lgb = lgbm.predict_proba(X_cat.iloc[val_idx])[:, 1]
        oof_lgb[val_idx] = pred_lgb
        test_lgb += lgbm.predict_proba(Xt_cat)[:, 1] / n_splits
        ll_lgb, auc_lgb = evaluate_metrics(y_va, pred_lgb)
        print(f"  LightGBM Fold {f_num}: LogLoss {ll_lgb:.5f} | ROC-AUC {auc_lgb:.5f} | Proxy {proxy(ll_lgb, auc_lgb):.5f} | Iter {lgbm.best_iteration_} ({time.time()-t_m:.1f}s)", flush=True)
        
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
            random_state=seed + fold,
            n_jobs=3
        )
        xg.fit(X_cat.iloc[trn_idx], y_tr, eval_set=[(X_cat.iloc[val_idx], y_va)], verbose=False)
        pred_xgb = xg.predict_proba(X_cat.iloc[val_idx])[:, 1]
        oof_xgb[val_idx] = pred_xgb
        test_xgb += xg.predict_proba(Xt_cat)[:, 1] / n_splits
        ll_xgb, auc_xgb = evaluate_metrics(y_va, pred_xgb)
        print(f"  XGBoost  Fold {f_num}: LogLoss {ll_xgb:.5f} | ROC-AUC {auc_xgb:.5f} | Proxy {proxy(ll_xgb, auc_xgb):.5f} | Iter {xg.best_iteration} ({time.time()-t_m:.1f}s)", flush=True)
        
    print("\n[3/5] Overall 5-Fold OOF Metrics for Feature Set v6:", flush=True)
    for name, oof in [("CatBoost v6", oof_cb), ("LightGBM v6", oof_lgb), ("XGBoost v6", oof_xgb)]:
        ll, auc = evaluate_metrics(y_true, oof)
        print(f"  {name:15s} -> LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy Score: {proxy(ll, auc):.5f}", flush=True)
        
    # Save OOF arrays
    oof_dir = ROOT / "oof_v6"
    oof_dir.mkdir(exist_ok=True)
    np.save(oof_dir / "oof_cb.npy", oof_cb); np.save(oof_dir / "test_cb.npy", test_cb)
    np.save(oof_dir / "oof_lgb.npy", oof_lgb); np.save(oof_dir / "test_lgb.npy", test_lgb)
    np.save(oof_dir / "oof_xgb.npy", oof_xgb); np.save(oof_dir / "test_xgb.npy", test_xgb)
    
    # Optimal Ensemble of v6 Models
    def obj_v6(w):
        w1, w2, w3 = w
        p = (w1 * oof_cb + w2 * oof_lgb + w3 * oof_xgb) / (w1 + w2 + w3)
        return log_loss(y_true, np.clip(p, 1e-15, 1.0 - 1e-15))
    res_v6 = minimize(obj_v6, [0.70, 0.20, 0.10], bounds=[(0, 1), (0, 1), (0, 1)], method="Nelder-Mead")
    w_v6 = res_v6.x / np.sum(res_v6.x)
    print(f"\nv6 Optimal Model Weights: CatBoost={w_v6[0]:.3f}, LightGBM={w_v6[1]:.3f}, XGBoost={w_v6[2]:.3f}", flush=True)
    
    oof_v6 = w_v6[0] * oof_cb + w_v6[1] * oof_lgb + w_v6[2] * oof_xgb
    test_v6_pred = w_v6[0] * test_cb + w_v6[1] * test_lgb + w_v6[2] * test_xgb
    
    ll_v6_raw, auc_v6_raw = evaluate_metrics(y_true, oof_v6)
    print(f"v6 Raw Blend OOF    -> LogLoss: {ll_v6_raw:.5f} | ROC-AUC: {auc_v6_raw:.5f} | Proxy: {proxy(ll_v6_raw, auc_v6_raw):.5f}", flush=True)
    
    # Cross-fitted Platt Scaling for standalone v6
    cf_v6 = np.zeros(len(y_true))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(oof_v6, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_v6[tr])[:, None], y_true[tr])
        cf_v6[va] = c.predict_proba(logit(oof_v6[va])[:, None])[:, 1]
        
    cal = LogisticRegression(C=1e6).fit(logit(oof_v6)[:, None], y_true)
    test_v6_cal = np.clip(cal.predict_proba(logit(test_v6_pred)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_v6_cal, auc_v6_cal = evaluate_metrics(y_true, cf_v6)
    score_v6 = proxy(ll_v6_cal, auc_v6_cal)
    print(f"v6 Calibrated Blend -> LogLoss: {ll_v6_cal:.5f} | ROC-AUC: {auc_v6_cal:.5f} | Proxy Score: {score_v6:.5f}", flush=True)
    
    # -------------------------------------------------------------
    # [4/5] Multi-Generation Master Super-Ensemble (v4 + v5 + v6)
    # -------------------------------------------------------------
    print("\n[4/5] Computing Multi-Generation Master Blend (v4 + v5 + v6)...", flush=True)
    oof_v4_cb = np.load(ROOT / "oof_v4/oof_cb.npy"); test_v4_cb = np.load(ROOT / "oof_v4/test_cb.npy")
    oof_v5_cb = np.load(ROOT / "oof_v5/oof_cb.npy"); test_v5_cb = np.load(ROOT / "oof_v5/test_cb.npy")
    
    master_oofs = [oof_v4_cb, oof_v5_cb, oof_cb, oof_lgb]
    master_tests = [test_v4_cb, test_v5_cb, test_cb, test_lgb]
    master_names = ["v4_cb", "v5_cb", "v6_cb", "v6_lgb"]
    
    def obj_master(w):
        w = np.maximum(w, 0)
        w = w / np.sum(w)
        p = sum(w[i] * master_oofs[i] for i in range(len(w)))
        return log_loss(y_true, np.clip(p, 1e-15, 1 - 1e-15))
        
    res_m = minimize(obj_master, [0.30, 0.25, 0.35, 0.10], method="Nelder-Mead")
    w_m = np.maximum(res_m.x, 0) / np.sum(np.maximum(res_m.x, 0))
    
    print("Master Blend Weights:")
    for name, w in zip(master_names, w_m):
        print(f"  {name:10s}: {w:6.4f} ({w*100:5.1f}%)")
        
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
    print(f"Master Calibrated Blend -> LogLoss: {ll_m_cal:.5f} | ROC-AUC: {auc_m_cal:.5f} | Proxy Score: {score_master:.5f}", flush=True)

    # -------------------------------------------------------------
    # [5/5] Export Submissions
    # -------------------------------------------------------------
    print("\n[5/5] Exporting Submissions & Provenance Metadata...", flush=True)
    
    common_meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "script_sha256": sha(__file__),
        "features_sha256": sha(ROOT / "src/features_v6.py"),
        "train_sha256": sha(ROOT / "data/raw/Train.csv"),
        "test_sha256": sha(ROOT / "data/raw/Test.csv"),
        "python": platform.python_version(),
        "catboost": "1.2.10",
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
        "n_features": len(feature_cols),
        "total_seconds": round(time.time() - t_start, 1)
    }
    
    # 1. Standalone v6 Calibrated
    sub_path_v6 = ROOT / "submissions/sub_ensemble_v6_calibrated.csv"
    sub_v6 = pd.DataFrame({"ID": test_ids, "Target": test_v6_cal})
    sub_v6.to_csv(sub_path_v6, index=False)
    
    json_v6 = ROOT / "submissions/sub_ensemble_v6_calibrated.csv.json"
    rec_v6 = {
        **common_meta,
        "what": "Calibrated CatBoost + LightGBM + XGBoost Ensemble on Feature Set v6 (Regime Change & Liquidity Cliffs)",
        "weights": {"catboost": round(float(w_v6[0]), 4), "lightgbm": round(float(w_v6[1]), 4), "xgboost": round(float(w_v6[2]), 4)},
        "oof_logloss_raw": round(float(ll_v6_raw), 5),
        "oof_auc_raw": round(float(auc_v6_raw), 5),
        "oof_logloss_crossfit_calibrated": round(float(ll_v6_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_v6_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_v6), 5),
        "calibrator_slope": round(float(cal.coef_[0, 0]), 4),
        "calibrator_intercept": round(float(cal.intercept_[0]), 4),
        "file_sha256": sha(sub_path_v6),
        "target_mean": round(float(test_v6_cal.mean()), 5),
        "target_min": round(float(test_v6_cal.min()), 6),
        "target_max": round(float(test_v6_cal.max()), 6)
    }
    json_v6.write_text(json.dumps(rec_v6, indent=2))
    print(f"Saved: {sub_path_v6.name}")
    print(f"  Mean: {test_v6_cal.mean():.4f} | Proxy Score: {score_v6:.5f}")
    
    # 2. Grand Master v4 + v5 + v6 Calibrated
    sub_path_m = ROOT / "submissions/sub_grand_v456_super_ensemble.csv"
    sub_m = pd.DataFrame({"ID": test_ids, "Target": test_master_cal})
    sub_m.to_csv(sub_path_m, index=False)
    
    json_m = ROOT / "submissions/sub_grand_v456_super_ensemble.csv.json"
    rec_m = {
        **common_meta,
        "what": "Grand Super-Ensemble combining v4, v5, and v6 (Regime Change) with Cross-Fitted Platt Calibration",
        "weights": {k: round(float(v), 4) for k, v in zip(master_names, w_m)},
        "oof_logloss_crossfit_calibrated": round(float(ll_m_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_m_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_master), 5),
        "file_sha256": sha(sub_path_m),
        "target_mean": round(float(test_master_cal.mean()), 5),
        "target_min": round(float(test_master_cal.min()), 6),
        "target_max": round(float(test_master_cal.max()), 6)
    }
    json_m.write_text(json.dumps(rec_m, indent=2))
    print(f"Saved: {sub_path_m.name}")
    print(f"  Mean: {test_master_cal.mean():.4f} | Proxy Score: {score_master:.5f}")
    
    print("\n" + "=" * 72, flush=True)
    print(f" V6 TRAINING COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
