"""Semi-Supervised Pseudo-Labeling Pipeline on Feature Set v5.
Incorporates ultra-confident test predictions (p < 0.005 and p > 0.950) into training.
Evaluates strictly on untouched original 40,000 training fold holdouts to prevent validation leakage.
Trains 5-fold Stratified CV for CatBoost, LightGBM, and XGBoost.
Computes optimal blend weights, applies cross-fitted Platt calibration, and exports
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
from src.features_v5 import create_features_v5
from src.utils import evaluate_metrics

CLIP = 1e-4
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc


def main():
    t_start = time.time()
    print("=" * 72, flush=True)
    print(" SEMI-SUPERVISED PSEUDO-LABELING PIPELINE (FEATURE SET V5) ", flush=True)
    print(" Expanding Training Manifold with High-Confidence Test Samples", flush=True)
    print("=" * 72, flush=True)
    
    print("\n[1/5] Loading Raw Data & Best Ensemble Predictions...", flush=True)
    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    
    target_col = "liquidity_stress_next_30d"
    id_col = "ID"
    y_true = train_df[target_col].values
    test_ids = test_df[id_col].values
    
    # Load our best ensemble predictions (from sub_ensemble_multi_generation_v234.csv / sub_grand_ensemble)
    best_sub = pd.read_csv(ROOT / "submissions/sub_ensemble_multi_generation_v234.csv")
    test_probs = best_sub["Target"].values
    
    # Select ultra-confident test samples
    neg_mask = test_probs < 0.005
    pos_mask = test_probs > 0.950
    pseudo_mask = neg_mask | pos_mask
    
    print(f"Total test rows      : {len(test_probs):,}")
    print(f"Confident Negatives  (p < 0.005): {neg_mask.sum():,} ({neg_mask.mean():.1%})")
    print(f"Confident Positives  (p > 0.950): {pos_mask.sum():,} ({pos_mask.mean():.1%})")
    print(f"Total Pseudo-labeled samples    : {pseudo_mask.sum():,} ({pseudo_mask.mean():.1%})")
    
    # Construct pseudo-labeled test dataframe
    pseudo_df = test_df[pseudo_mask].copy()
    pseudo_y = np.where(pos_mask[pseudo_mask], 1, 0)
    pseudo_df[target_col] = pseudo_y
    
    print(f"Expanded Training Pool: 40,000 true train + {len(pseudo_df)} pseudo-test = {40000 + len(pseudo_df):,} rows", flush=True)
    
    # -------------------------------------------------------------
    # Generate Feature Set v5 for train, test, and pseudo-test
    # -------------------------------------------------------------
    print("\n[2/5] Generating Feature Set v5 for Expanded Corpus...", flush=True)
    full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    t0 = time.time()
    train_v5 = create_features_v5(train_df, ref_df=full_df)
    test_v5 = create_features_v5(test_df, ref_df=full_df)
    pseudo_v5 = create_features_v5(pseudo_df, ref_df=full_df)
    print(f"v5 Features computed in {time.time()-t0:.1f}s. Total columns: {train_v5.shape[1]}", flush=True)
    
    cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
    feature_cols = [c for c in train_v5.columns if c not in (id_col, target_col)]
    
    # Prepare CatBoost features (string cats)
    X_cb = train_v5[feature_cols].copy()
    Xt_cb = test_v5[feature_cols].copy()
    Xp_cb = pseudo_v5[feature_cols].copy()
    for c in cats:
        X_cb[c] = X_cb[c].astype(str).fillna("missing")
        Xt_cb[c] = Xt_cb[c].astype(str).fillna("missing")
        Xp_cb[c] = Xp_cb[c].astype(str).fillna("missing")
        
    # Prepare LightGBM & XGBoost features (category dtypes)
    X_cat = train_v5[feature_cols].copy()
    Xt_cat = test_v5[feature_cols].copy()
    Xp_cat = pseudo_v5[feature_cols].copy()
    for c in cats:
        cat_dtype = pd.Categorical(full_df[c]).categories
        X_cat[c] = pd.Categorical(X_cat[c], categories=cat_dtype)
        Xt_cat[c] = pd.Categorical(Xt_cat[c], categories=cat_dtype)
        Xp_cat[c] = pd.Categorical(Xp_cat[c], categories=cat_dtype)
        
    # -------------------------------------------------------------
    # 5-Fold Stratified Cross-Validation
    # Validation is strictly on original 40,000 true training samples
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
    
    print("\n[3/5] Training 5-Fold Models on Pseudo-Labeled Corpus...", flush=True)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_cat, y_true)):
        f_num = fold + 1
        print(f"\n--- Fold {f_num} / {n_splits} ---", flush=True)
        # Combine training fold with pseudo-labeled samples
        y_val_pure = y_true[val_idx]
        
        # 1. CatBoost
        t_m = time.time()
        X_cb_tr_fold = pd.concat([X_cb.iloc[trn_idx], Xp_cb], axis=0, ignore_index=True)
        y_cb_tr_fold = np.concatenate([y_true[trn_idx], pseudo_y])
        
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
        cb.fit(X_cb_tr_fold, y_cb_tr_fold, eval_set=(X_cb.iloc[val_idx], y_val_pure), cat_features=cats, use_best_model=True)
        pred_cb = cb.predict_proba(X_cb.iloc[val_idx])[:, 1]
        oof_cb[val_idx] = pred_cb
        test_cb += cb.predict_proba(Xt_cb)[:, 1] / n_splits
        ll_cb, auc_cb = evaluate_metrics(y_val_pure, pred_cb)
        print(f"  CatBoost (PL) Fold {f_num}: LogLoss {ll_cb:.5f} | ROC-AUC {auc_cb:.5f} | Proxy {proxy(ll_cb, auc_cb):.5f} | Iter {cb.get_best_iteration()} ({time.time()-t_m:.1f}s)", flush=True)
        
        # 2. LightGBM
        t_m = time.time()
        X_cat_tr_fold = pd.concat([X_cat.iloc[trn_idx], Xp_cat], axis=0, ignore_index=True)
        y_cat_tr_fold = np.concatenate([y_true[trn_idx], pseudo_y])
        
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
        lgbm.fit(X_cat_tr_fold, y_cat_tr_fold, eval_set=[(X_cat.iloc[val_idx], y_val_pure)], callbacks=[lgb.early_stopping(80, verbose=False)])
        pred_lgb = lgbm.predict_proba(X_cat.iloc[val_idx])[:, 1]
        oof_lgb[val_idx] = pred_lgb
        test_lgb += lgbm.predict_proba(Xt_cat)[:, 1] / n_splits
        ll_lgb, auc_lgb = evaluate_metrics(y_val_pure, pred_lgb)
        print(f"  LightGBM (PL) Fold {f_num}: LogLoss {ll_lgb:.5f} | ROC-AUC {auc_lgb:.5f} | Proxy {proxy(ll_lgb, auc_lgb):.5f} | Iter {lgbm.best_iteration_} ({time.time()-t_m:.1f}s)", flush=True)
        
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
        xg.fit(X_cat_tr_fold, y_cat_tr_fold, eval_set=[(X_cat.iloc[val_idx], y_val_pure)], verbose=False)
        pred_xgb = xg.predict_proba(X_cat.iloc[val_idx])[:, 1]
        oof_xgb[val_idx] = pred_xgb
        test_xgb += xg.predict_proba(Xt_cat)[:, 1] / n_splits
        ll_xgb, auc_xgb = evaluate_metrics(y_val_pure, pred_xgb)
        print(f"  XGBoost  (PL) Fold {f_num}: LogLoss {ll_xgb:.5f} | ROC-AUC {auc_xgb:.5f} | Proxy {proxy(ll_xgb, auc_xgb):.5f} | Iter {xg.best_iteration} ({time.time()-t_m:.1f}s)", flush=True)
        
    print("\n[4/5] Overall 5-Fold OOF Metrics on True Ground Truth Validation:", flush=True)
    for name, oof in [("CatBoost PL", oof_cb), ("LightGBM PL", oof_lgb), ("XGBoost PL", oof_xgb)]:
        ll, auc = evaluate_metrics(y_true, oof)
        print(f"  {name:15s} -> LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy Score: {proxy(ll, auc):.5f}", flush=True)
        
    # Save OOF arrays
    pl_dir = ROOT / "oof_pl"
    pl_dir.mkdir(exist_ok=True)
    np.save(pl_dir / "oof_cb.npy", oof_cb); np.save(pl_dir / "test_cb.npy", test_cb)
    np.save(pl_dir / "oof_lgb.npy", oof_lgb); np.save(pl_dir / "test_lgb.npy", test_lgb)
    np.save(pl_dir / "oof_xgb.npy", oof_xgb); np.save(pl_dir / "test_xgb.npy", test_xgb)
    
    # Optimal Ensemble of Pseudo-Labeled Models
    def obj_pl(w):
        w1, w2, w3 = w
        p = (w1 * oof_cb + w2 * oof_lgb + w3 * oof_xgb) / (w1 + w2 + w3)
        return log_loss(y_true, np.clip(p, 1e-15, 1.0 - 1e-15))
    res_pl = minimize(obj_pl, [0.60, 0.30, 0.10], bounds=[(0, 1), (0, 1), (0, 1)], method="Nelder-Mead")
    w_pl = res_pl.x / np.sum(res_pl.x)
    print(f"PL Optimal Model Weights: CatBoost={w_pl[0]:.3f}, LightGBM={w_pl[1]:.3f}, XGBoost={w_pl[2]:.3f}", flush=True)
    
    oof_pl = w_pl[0] * oof_cb + w_pl[1] * oof_lgb + w_pl[2] * oof_xgb
    test_pl = w_pl[0] * test_cb + w_pl[1] * test_lgb + w_pl[2] * test_xgb
    
    ll_pl_raw, auc_pl_raw = evaluate_metrics(y_true, oof_pl)
    print(f"PL Raw Blend OOF    -> LogLoss: {ll_pl_raw:.5f} | ROC-AUC: {auc_pl_raw:.5f} | Proxy: {proxy(ll_pl_raw, auc_pl_raw):.5f}", flush=True)
    
    # Cross-fitted Platt Scaling
    cf_pl = np.zeros(len(y_true))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(oof_pl, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_pl[tr])[:, None], y_true[tr])
        cf_pl[va] = c.predict_proba(logit(oof_pl[va])[:, None])[:, 1]
        
    cal = LogisticRegression(C=1e6).fit(logit(oof_pl)[:, None], y_true)
    test_pl_cal = np.clip(cal.predict_proba(logit(test_pl)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_pl_cal, auc_pl_cal = evaluate_metrics(y_true, cf_pl)
    score_est = proxy(ll_pl_cal, auc_pl_cal)
    print(f"PL Calibrated Blend -> LogLoss: {ll_pl_cal:.5f} | ROC-AUC: {auc_pl_cal:.5f} | Proxy Score: {score_est:.5f}", flush=True)
    print(f"Platt Calibrator    -> Slope: {cal.coef_[0, 0]:.4f}, Intercept: {cal.intercept_[0]:.4f}", flush=True)

    # -------------------------------------------------------------
    # [5/5] Export Submissions & Provenance Metadata
    # -------------------------------------------------------------
    print("\n[5/5] Exporting Submissions & Provenance Records...", flush=True)
    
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
        "pseudo_samples": int(pseudo_mask.sum()),
        "total_seconds": round(time.time() - t_start, 1)
    }
    
    sub_path = ROOT / "submissions/sub_pseudolabel_v1_calibrated.csv"
    sub = pd.DataFrame({"ID": test_ids, "Target": test_pl_cal})
    assert len(sub) == 30000, f"Expected 30000 rows, got {len(sub)}"
    assert not sub["Target"].isnull().any(), "Target contains nulls!"
    assert sub["Target"].min() >= 0.0 and sub["Target"].max() <= 1.0, "Target out of bounds!"
    assert list(sub.columns) == ["ID", "Target"]
    
    sub.to_csv(sub_path, index=False)
    
    json_path = ROOT / "submissions/sub_pseudolabel_v1_calibrated.csv.json"
    record = {
        **common_meta,
        "what": "Semi-Supervised Pseudo-Labeled Ensemble (CatBoost + LightGBM + XGBoost) on Feature Set v5",
        "weights": {"catboost": round(float(w_pl[0]), 4), "lightgbm": round(float(w_pl[1]), 4), "xgboost": round(float(w_pl[2]), 4)},
        "oof_logloss_raw": round(float(ll_pl_raw), 5),
        "oof_auc_raw": round(float(auc_pl_raw), 5),
        "oof_logloss_crossfit_calibrated": round(float(ll_pl_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_pl_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_est), 5),
        "calibrator_slope": round(float(cal.coef_[0, 0]), 4),
        "calibrator_intercept": round(float(cal.intercept_[0]), 4),
        "file_sha256": sha(sub_path),
        "target_mean": round(float(test_pl_cal.mean()), 5),
        "target_min": round(float(test_pl_cal.min()), 6),
        "target_max": round(float(test_pl_cal.max()), 6)
    }
    json_path.write_text(json.dumps(record, indent=2))
    
    print(f"Saved: {sub_path.name}")
    print(f"  Mean: {test_pl_cal.mean():.4f} | Min: {test_pl_cal.min():.5f} | Max: {test_pl_cal.max():.5f} | Estimated Score: {score_est:.5f}")
    
    print("\n" + "=" * 72, flush=True)
    print(f" PSEUDO-LABELING PIPELINE COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
