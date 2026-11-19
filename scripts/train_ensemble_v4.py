"""Master multi-model training and ensembling pipeline on Feature Set v4.
Incorporates:
- Trajectory geometry, curvature, drawdown, flow residuals
- Specific channel breakdown (withdraw, deposit, bank, merchant/bills, P2P)
- Channel velocity (m1 vs m2, m1 vs m3, m1 vs m6)
- Ticket size dynamics
- Cash depletion acceleration (second differences)
- Customer demographic interaction ratios
Trains 5-fold Stratified CV for CatBoost, LightGBM, and XGBoost.
Computes optimal blending weights, applies cross-fitted Platt calibration, and exports
cryptographically verified submissions.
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
from src.features_v4 import create_features_v4
from src.utils import evaluate_metrics

CLIP = 1e-4
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc


def main():
    t_start = time.time()
    print("=" * 72, flush=True)
    print(" MASTER MULTI-MODEL PIPELINE ON FEATURE SET V4 ", flush=True)
    print(" Models: CatBoost + LightGBM + XGBoost (5-Fold Stratified CV)", flush=True)
    print("=" * 72, flush=True)
    
    print("\n[1/5] Loading Data & Generating Feature Set v4...", flush=True)
    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    
    target_col = "liquidity_stress_next_30d"
    id_col = "ID"
    y = train_df[target_col].values
    test_ids = test_df[id_col].values
    
    t0 = time.time()
    train_v4 = create_features_v4(train_df)
    test_v4 = create_features_v4(test_df)
    print(f"v4 Features generated in {time.time()-t0:.1f}s. Total columns: {train_v4.shape[1]}", flush=True)
    
    cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
    feature_cols = [c for c in train_v4.columns if c not in (id_col, target_col)]
    
    # -------------------------------------------------------------
    # Prepare algorithm-specific feature matrices
    # -------------------------------------------------------------
    # For CatBoost: categories as strings
    X_cb = train_v4[feature_cols].copy()
    Xt_cb = test_v4[feature_cols].copy()
    for c in cats:
        X_cb[c] = X_cb[c].astype(str).fillna("missing")
        Xt_cb[c] = Xt_cb[c].astype(str).fillna("missing")
        
    # For LightGBM & XGBoost: categories as pandas category dtype
    X_cat = train_v4[feature_cols].copy()
    Xt_cat = test_v4[feature_cols].copy()
    for c in cats:
        cat_dtype = pd.Categorical(pd.concat([train_df[c], test_df[c]])).categories
        X_cat[c] = pd.Categorical(X_cat[c], categories=cat_dtype)
        Xt_cat[c] = pd.Categorical(Xt_cat[c], categories=cat_dtype)
        
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    oof_cb = np.zeros(len(y))
    test_cb = np.zeros(len(test_df))
    
    oof_lgb = np.zeros(len(y))
    test_lgb = np.zeros(len(test_df))
    
    oof_xgb = np.zeros(len(y))
    test_xgb = np.zeros(len(test_df))
    
    print("\n[2/5] Training 5-Fold Models on Feature Set v4...", flush=True)
    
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
            random_seed=42 + fold,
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
            random_state=42 + fold,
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
            random_state=42 + fold,
            n_jobs=3
        )
        xg.fit(X_cat.iloc[trn_idx], y_tr, eval_set=[(X_cat.iloc[val_idx], y_va)], verbose=False)
        pred_xgb = xg.predict_proba(X_cat.iloc[val_idx])[:, 1]
        oof_xgb[val_idx] = pred_xgb
        test_xgb += xg.predict_proba(Xt_cat)[:, 1] / n_splits
        ll_xgb, auc_xgb = evaluate_metrics(y_va, pred_xgb)
        print(f"  XGBoost  Fold {f_num}: LogLoss {ll_xgb:.5f} | ROC-AUC {auc_xgb:.5f} | Proxy {proxy(ll_xgb, auc_xgb):.5f} | Iter {xg.best_iteration} ({time.time()-t_m:.1f}s)", flush=True)
        
    print("\n[3/5] Overall 5-Fold Individual Model Performance on Feature Set v4:", flush=True)
    models_oof = [("CatBoost", oof_cb), ("LightGBM", oof_lgb), ("XGBoost", oof_xgb)]
    for name, oof in models_oof:
        ll, auc = evaluate_metrics(y, oof)
        p = proxy(ll, auc)
        print(f"  {name:10s} -> LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy Score: {p:.5f}", flush=True)
        
    # Save raw arrays
    oof_dir = ROOT / "oof_v4"
    oof_dir.mkdir(exist_ok=True)
    np.save(oof_dir / "oof_cb.npy", oof_cb); np.save(oof_dir / "test_cb.npy", test_cb)
    np.save(oof_dir / "oof_lgb.npy", oof_lgb); np.save(oof_dir / "test_lgb.npy", test_lgb)
    np.save(oof_dir / "oof_xgb.npy", oof_xgb); np.save(oof_dir / "test_xgb.npy", test_xgb)
    
    # -------------------------------------------------------------
    # [4/5] Multi-Model Ensembling & Calibration
    # -------------------------------------------------------------
    print("\n[4/5] Finding Optimal Blend Weights & Calibrating...", flush=True)
    
    def objective(w):
        w1, w2, w3 = w
        w_sum = w1 + w2 + w3
        if w_sum <= 0: return 1e5
        p = (w1 * oof_cb + w2 * oof_lgb + w3 * oof_xgb) / w_sum
        p_c = np.clip(p, 1e-15, 1.0 - 1e-15)
        return log_loss(y, p_c)
    
    res = minimize(objective, [0.55, 0.35, 0.10], bounds=[(0, 1), (0, 1), (0, 1)], method="Nelder-Mead")
    opt_w = res.x / np.sum(res.x)
    w_cb, w_lgb, w_xgb = opt_w
    print(f"Optimal Weights: CatBoost={w_cb:.3f}, LightGBM={w_lgb:.3f}, XGBoost={w_xgb:.3f}", flush=True)
    
    # Blended OOF and test predictions
    oof_blend = w_cb * oof_cb + w_lgb * oof_lgb + w_xgb * oof_xgb
    test_blend = w_cb * test_cb + w_lgb * test_lgb + w_xgb * test_xgb
    
    ll_raw, auc_raw = evaluate_metrics(y, oof_blend)
    print(f"Raw Blend OOF      -> LogLoss: {ll_raw:.5f} | ROC-AUC: {auc_raw:.5f} | Proxy Score: {proxy(ll_raw, auc_raw):.5f}", flush=True)
    
    # Cross-fitted Platt Scaling
    cf_blend = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(oof_blend, y):
        c = LogisticRegression(C=1e6).fit(logit(oof_blend[tr])[:, None], y[tr])
        cf_blend[va] = c.predict_proba(logit(oof_blend[va])[:, None])[:, 1]
        
    cal = LogisticRegression(C=1e6).fit(logit(oof_blend)[:, None], y)
    test_blend_cal = np.clip(cal.predict_proba(logit(test_blend)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_cal, auc_cal = evaluate_metrics(y, cf_blend)
    score_est = proxy(ll_cal, auc_cal)
    print(f"Calibrated Blend   -> LogLoss: {ll_cal:.5f} | ROC-AUC: {auc_cal:.5f} | Proxy Score: {score_est:.5f}", flush=True)
    print(f"Platt Calibrator   -> Slope: {cal.coef_[0, 0]:.4f}, Intercept: {cal.intercept_[0]:.4f}", flush=True)
    
    # Also calibrate CatBoost alone for single-model comparison
    cf_cb = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(oof_cb, y):
        c = LogisticRegression(C=1e6).fit(logit(oof_cb[tr])[:, None], y[tr])
        cf_cb[va] = c.predict_proba(logit(oof_cb[va])[:, None])[:, 1]
    cal_cb = LogisticRegression(C=1e6).fit(logit(oof_cb)[:, None], y)
    test_cb_cal = np.clip(cal_cb.predict_proba(logit(test_cb)[:, None])[:, 1], CLIP, 1 - CLIP)
    ll_cb_cal, auc_cb_cal = evaluate_metrics(y, cf_cb)
    print(f"Calibrated CatBoost -> LogLoss: {ll_cb_cal:.5f} | ROC-AUC: {auc_cb_cal:.5f} | Proxy Score: {proxy(ll_cb_cal, auc_cb_cal):.5f}", flush=True)

    # -------------------------------------------------------------
    # [5/5] Export Submissions & Provenance Metadata
    # -------------------------------------------------------------
    print("\n[5/5] Generating Submissions & Provenance Records...", flush=True)
    
    common_meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "script_sha256": sha(__file__),
        "features_sha256": sha(ROOT / "src/features_v4.py"),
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
        "sub_ensemble_v4_calibrated.csv": (test_blend_cal, {
            "what": "Calibrated CatBoost + LightGBM + XGBoost Ensemble on Feature Set v4",
            "weights": {"catboost": round(float(w_cb), 4), "lightgbm": round(float(w_lgb), 4), "xgboost": round(float(w_xgb), 4)},
            "oof_logloss_raw": round(float(ll_raw), 5),
            "oof_auc_raw": round(float(auc_raw), 5),
            "oof_logloss_crossfit_calibrated": round(float(ll_cal), 5),
            "oof_auc_crossfit_calibrated": round(float(auc_cal), 5),
            "estimated_leaderboard_score_from_oof": round(float(score_est), 5),
            "calibrator_slope": round(float(cal.coef_[0, 0]), 4),
            "calibrator_intercept": round(float(cal.intercept_[0]), 4)
        }),
        "sub_catboost_v4_calibrated.csv": (test_cb_cal, {
            "what": "Calibrated CatBoost Single Model on Feature Set v4",
            "oof_logloss_crossfit_calibrated": round(float(ll_cb_cal), 5),
            "oof_auc_crossfit_calibrated": round(float(auc_cb_cal), 5),
            "estimated_leaderboard_score_from_oof": round(float(proxy(ll_cb_cal, auc_cb_cal)), 5),
            "calibrator_slope": round(float(cal_cb.coef_[0, 0]), 4),
            "calibrator_intercept": round(float(cal_cb.intercept_[0]), 4)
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
    print(f" PIPELINE COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
