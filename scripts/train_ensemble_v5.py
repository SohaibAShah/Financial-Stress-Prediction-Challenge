"""Master multi-model training and grand multi-generation ensembling pipeline.
Trains 5-fold Stratified CV on Feature Set v5 (with peer group segment/regional baselines).
Then performs grand ensembling across v3, v4, and v5 predictions with multi-seed diversity,
applies cross-fitted Platt calibration, and exports cryptographically verified submissions.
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
from src.features_v5 import create_features_v5
from src.utils import evaluate_metrics

CLIP = 1e-4
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc


def main():
    t_start = time.time()
    print("=" * 72, flush=True)
    print(" MASTER MULTI-MODEL PIPELINE ON FEATURE SET V5 & GRAND ENSEMBLE ", flush=True)
    print(" Models: CatBoost + LightGBM + XGBoost (5-Fold Stratified CV, Seed 100)", flush=True)
    print("=" * 72, flush=True)
    
    print("\n[1/5] Loading Data & Generating Feature Set v5...", flush=True)
    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    
    target_col = "liquidity_stress_next_30d"
    id_col = "ID"
    y = train_df[target_col].values
    test_ids = test_df[id_col].values
    
    # Generate v5 features using full dataset as reference for medians
    full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    t0 = time.time()
    train_v5 = create_features_v5(train_df, ref_df=full_df)
    test_v5 = create_features_v5(test_df, ref_df=full_df)
    print(f"v5 Features generated in {time.time()-t0:.1f}s. Total columns: {train_v5.shape[1]}", flush=True)
    
    cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
    feature_cols = [c for c in train_v5.columns if c not in (id_col, target_col)]
    
    X_cb = train_v5[feature_cols].copy()
    Xt_cb = test_v5[feature_cols].copy()
    for c in cats:
        X_cb[c] = X_cb[c].astype(str).fillna("missing")
        Xt_cb[c] = Xt_cb[c].astype(str).fillna("missing")
        
    X_cat = train_v5[feature_cols].copy()
    Xt_cat = test_v5[feature_cols].copy()
    for c in cats:
        cat_dtype = pd.Categorical(pd.concat([train_df[c], test_df[c]])).categories
        X_cat[c] = pd.Categorical(X_cat[c], categories=cat_dtype)
        Xt_cat[c] = pd.Categorical(Xt_cat[c], categories=cat_dtype)
        
    n_splits = 5
    seed = 100  # Independent seed for variance reduction
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_cb = np.zeros(len(y))
    test_cb = np.zeros(len(test_df))
    oof_lgb = np.zeros(len(y))
    test_lgb = np.zeros(len(test_df))
    oof_xgb = np.zeros(len(y))
    test_xgb = np.zeros(len(test_df))
    
    print(f"\n[2/5] Training 5-Fold Models on Feature Set v5 (Seed {seed})...", flush=True)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_cat, y)):
        f_num = fold + 1
        print(f"\n--- Fold {f_num} / {n_splits} ---", flush=True)
        y_tr, y_va = y[trn_idx], y[val_idx]
        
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
        
    print("\n[3/5] Overall 5-Fold Individual Model Performance on Feature Set v5:", flush=True)
    for name, oof in [("CatBoost", oof_cb), ("LightGBM", oof_lgb), ("XGBoost", oof_xgb)]:
        ll, auc = evaluate_metrics(y, oof)
        print(f"  {name:10s} -> LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy Score: {proxy(ll, auc):.5f}", flush=True)
        
    # Save v5 arrays
    oof_dir = ROOT / "oof_v5"
    oof_dir.mkdir(exist_ok=True)
    np.save(oof_dir / "oof_cb.npy", oof_cb); np.save(oof_dir / "test_cb.npy", test_cb)
    np.save(oof_dir / "oof_lgb.npy", oof_lgb); np.save(oof_dir / "test_lgb.npy", test_lgb)
    np.save(oof_dir / "oof_xgb.npy", oof_xgb); np.save(oof_dir / "test_xgb.npy", test_xgb)
    
    # -------------------------------------------------------------
    # [4/5] Grand Multi-Generation Ensembling & Calibration
    # -------------------------------------------------------------
    print("\n[4/5] Multi-Generation Ensembling & Variance Reduction...", flush=True)
    # Load previously trained v3 and v4 predictions
    oof_cb_v3 = np.load(ROOT / "oof_v3/oof_cb.npy"); test_cb_v3 = np.load(ROOT / "oof_v3/test_cb.npy")
    oof_lgb_v3 = np.load(ROOT / "oof_v3/oof_lgb.npy"); test_lgb_v3 = np.load(ROOT / "oof_v3/test_lgb.npy")
    oof_v3 = 0.744 * oof_cb_v3 + 0.256 * oof_lgb_v3
    test_v3 = 0.744 * test_cb_v3 + 0.256 * test_lgb_v3
    
    oof_cb_v4 = np.load(ROOT / "oof_v4/oof_cb.npy"); test_cb_v4 = np.load(ROOT / "oof_v4/test_cb.npy")
    oof_lgb_v4 = np.load(ROOT / "oof_v4/oof_lgb.npy"); test_lgb_v4 = np.load(ROOT / "oof_v4/test_lgb.npy")
    oof_v4 = 0.861 * oof_cb_v4 + 0.139 * oof_lgb_v4
    test_v4 = 0.861 * test_cb_v4 + 0.139 * test_lgb_v4
    
    # v5 blend
    def obj_v5(w):
        w1, w2, w3 = w
        p = (w1 * oof_cb + w2 * oof_lgb + w3 * oof_xgb) / (w1 + w2 + w3)
        return log_loss(y, np.clip(p, 1e-15, 1.0 - 1e-15))
    res_v5 = minimize(obj_v5, [0.60, 0.30, 0.10], bounds=[(0, 1), (0, 1), (0, 1)], method="Nelder-Mead")
    w_v5 = res_v5.x / np.sum(res_v5.x)
    oof_v5 = w_v5[0] * oof_cb + w_v5[1] * oof_lgb + w_v5[2] * oof_xgb
    test_v5_pred = w_v5[0] * test_cb + w_v5[1] * test_lgb + w_v5[2] * test_xgb
    print(f"v5 Optimal Model Weights: CatBoost={w_v5[0]:.3f}, LightGBM={w_v5[1]:.3f}, XGBoost={w_v5[2]:.3f}", flush=True)
    
    # Global Multi-Generation Blend (v3 + v4 + v5)
    def obj_global(w):
        w1, w2, w3 = w
        p = (w1 * oof_v3 + w2 * oof_v4 + w3 * oof_v5) / (w1 + w2 + w3)
        return log_loss(y, np.clip(p, 1e-15, 1.0 - 1e-15))
    res_g = minimize(obj_global, [0.25, 0.40, 0.35], bounds=[(0, 1), (0, 1), (0, 1)], method="Nelder-Mead")
    wg = res_g.x / np.sum(res_g.x)
    print(f"Grand Ensemble Weights: v3={wg[0]:.3f}, v4={wg[1]:.3f}, v5={wg[2]:.3f}", flush=True)
    
    oof_grand = wg[0] * oof_v3 + wg[1] * oof_v4 + wg[2] * oof_v5
    test_grand = wg[0] * test_v3 + wg[1] * test_v4 + wg[2] * test_v5_pred
    
    ll_g_raw, auc_g_raw = evaluate_metrics(y, oof_grand)
    print(f"Grand Raw Blend OOF -> LogLoss: {ll_g_raw:.5f} | ROC-AUC: {auc_g_raw:.5f} | Proxy Score: {proxy(ll_g_raw, auc_g_raw):.5f}", flush=True)
    
    # Cross-fitted Platt Scaling
    cf_grand = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(oof_grand, y):
        c = LogisticRegression(C=1e6).fit(logit(oof_grand[tr])[:, None], y[tr])
        cf_grand[va] = c.predict_proba(logit(oof_grand[va])[:, None])[:, 1]
        
    cal = LogisticRegression(C=1e6).fit(logit(oof_grand)[:, None], y)
    test_grand_cal = np.clip(cal.predict_proba(logit(test_grand)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_g_cal, auc_g_cal = evaluate_metrics(y, cf_grand)
    score_est = proxy(ll_g_cal, auc_g_cal)
    print(f"Grand Calibrated    -> LogLoss: {ll_g_cal:.5f} | ROC-AUC: {auc_g_cal:.5f} | Proxy Score: {score_est:.5f}", flush=True)
    print(f"Platt Calibrator    -> Slope: {cal.coef_[0, 0]:.4f}, Intercept: {cal.intercept_[0]:.4f}", flush=True)

    # -------------------------------------------------------------
    # [5/5] Export Submissions & Provenance Metadata
    # -------------------------------------------------------------
    print("\n[5/5] Generating Submissions & Provenance Records...", flush=True)
    
    common_meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "script_sha256": sha(__file__),
        "features_sha256": sha(ROOT / "src/features_v5.py"),
        "train_sha256": sha(ROOT / "data/raw/Train.csv"),
        "test_sha256": sha(ROOT / "data/raw/Test.csv"),
        "python": platform.python_version(),
        "catboost": "1.2.10",
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
        "n_features": len(feature_cols),
        "total_seconds": round(time.time() - t_start, 1)
    }
    
    subs = {
        "sub_grand_ensemble_v345_calibrated.csv": (test_grand_cal, {
            "what": "Grand Calibrated Multi-Generation Ensemble across Feature Sets v3, v4, and v5 with Multi-Seed Diversity",
            "weights": {"v3": round(float(wg[0]), 4), "v4": round(float(wg[1]), 4), "v5": round(float(wg[2]), 4)},
            "oof_logloss_raw": round(float(ll_g_raw), 5),
            "oof_auc_raw": round(float(auc_g_raw), 5),
            "oof_logloss_crossfit_calibrated": round(float(ll_g_cal), 5),
            "oof_auc_crossfit_calibrated": round(float(auc_g_cal), 5),
            "estimated_leaderboard_score_from_oof": round(float(score_est), 5),
            "calibrator_slope": round(float(cal.coef_[0, 0]), 4),
            "calibrator_intercept": round(float(cal.intercept_[0]), 4)
        })
    }
    
    for filename, (preds, meta_dict) in subs.items():
        sub_path = ROOT / "submissions" / filename
        sub = pd.DataFrame({"ID": test_ids, "Target": preds})
        assert len(sub) == 30000, f"Expected 30000 rows, got {len(sub)}"
        assert not sub["Target"].isnull().any(), "Target contains nulls!"
        assert sub["Target"].min() >= 0.0 and sub["Target"].max() <= 1.0, "Target out of bounds!"
        assert list(sub.columns) == ["ID", "Target"]
        
        sub.to_csv(sub_path, index=False)
        json_path = ROOT / "submissions" / f"{filename}.json"
        record = {**common_meta, **meta_dict, "file_sha256": sha(sub_path),
                  "target_mean": round(float(preds.mean()), 5),
                  "target_min": round(float(preds.min()), 6),
                  "target_max": round(float(preds.max()), 6)}
        json_path.write_text(json.dumps(record, indent=2))
        print(f"Saved: {sub_path.name}")
        print(f"  Mean: {preds.mean():.4f} | Min: {preds.min():.5f} | Max: {preds.max():.5f} | Estimated Score: {meta_dict['estimated_leaderboard_score_from_oof']:.5f}")
        
    print("\n" + "=" * 72, flush=True)
    print(f" GRAND PIPELINE COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
