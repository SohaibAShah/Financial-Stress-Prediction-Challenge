"""Champion 5-Fold Multi-Seed Stratified CV Pipeline on Feature Set v8.
Features: 544 total features (Feature Set v7 + Empirical Bayes Out-Of-Fold Target Encoding).
Multi-Seed Diversity: CatBoost (Seed 42 & 100) + LightGBM + XGBoost.
Grand Super-Ensemble: Global Nelder-Mead optimization across v5, v6, v7, and v8 models.
Calibration: 5-Fold Cross-Fitted Platt Scaling.
Exports:
  - submissions/sub_ensemble_v8_calibrated.csv
  - submissions/sub_champion_v8_super_ensemble.csv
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
from src.features_v7 import create_features_v7
from src.features_v8 import compute_target_encodings, INTERACTIONS
from src.utils import evaluate_metrics

CLIP = 1e-4
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc


def main():
    t_start = time.time()
    print("=" * 74, flush=True)
    print(" CHAMPION MULTI-SEED ENSEMBLE PIPELINE (FEATURE SET V8) ", flush=True)
    print(" Out-Of-Fold Empirical Bayes Target Encoding + Multi-Seed Trees ", flush=True)
    print("=" * 74, flush=True)
    
    print("\n[1/5] Loading Raw Data & Generating Feature Set v7 Base...", flush=True)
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
    print(f"Base Features computed in {time.time()-t0:.1f}s. Columns: {train_v7.shape[1]}", flush=True)
    
    cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
    feature_cols = [c for c in train_v7.columns if c not in (id_col, target_col)]
    
    # Prepare base string cats for CatBoost
    X_cb_base = train_v7[feature_cols].copy()
    Xt_cb_base = test_v7[feature_cols].copy()
    for c in cats:
        X_cb_base[c] = X_cb_base[c].astype(str).fillna("missing")
        Xt_cb_base[c] = Xt_cb_base[c].astype(str).fillna("missing")
        
    # Prepare base category dtypes for LightGBM & XGBoost
    X_cat_base = train_v7[feature_cols].copy()
    Xt_cat_base = test_v7[feature_cols].copy()
    for c in cats:
        cat_dtype = pd.Categorical(full_df[c] if c in full_df.columns else train_v7[c]).categories
        X_cat_base[c] = pd.Categorical(X_cat_base[c], categories=cat_dtype)
        Xt_cat_base[c] = pd.Categorical(Xt_cat_base[c], categories=cat_dtype)
        
    # -------------------------------------------------------------
    # 5-Fold Stratified Cross-Validation with OOF Target Encoding
    # -------------------------------------------------------------
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    oof_cb_s42 = np.zeros(len(y_true)); test_cb_s42 = np.zeros(len(test_df))
    oof_cb_s100 = np.zeros(len(y_true)); test_cb_s100 = np.zeros(len(test_df))
    oof_lgb = np.zeros(len(y_true)); test_lgb = np.zeros(len(test_df))
    oof_xgb = np.zeros(len(y_true)); test_xgb = np.zeros(len(test_df))
    
    print("\n[2/5] Training 5-Fold Models with Multi-Seed Diversity & OOF-TE...", flush=True)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(train_df, y_true)):
        f_num = fold + 1
        print(f"\n--- Fold {f_num} / {n_splits} ---", flush=True)
        y_tr, y_va = y_true[trn_idx], y_true[val_idx]
        
        # Compute Out-of-Fold Target Encodings for this fold
        val_te, test_te_fold = compute_target_encodings(train_df, test_df, y_true, trn_idx, val_idx, smoothing=25.0)
        
        # Build training fold TE
        # For training fold, compute internal out-of-fold target encoding across sub-folds to prevent train overfitting
        sub_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        trn_te = {k: np.zeros(len(trn_idx)) for k in INTERACTIONS}
        for sub_tr, sub_va in sub_skf.split(trn_idx, y_tr):
            global_sub_mean = float(y_tr[sub_tr].mean())
            sub_val_idx_global = trn_idx[sub_va]
            sub_trn_idx_global = trn_idx[sub_tr]
            v_te, _ = compute_target_encodings(train_df, test_df, y_true, sub_trn_idx_global, sub_val_idx_global, smoothing=25.0)
            for k in INTERACTIONS:
                trn_te[k][sub_va] = v_te[k]
                
        # Assemble complete fold feature frames
        X_tr_fold_cb = X_cb_base.iloc[trn_idx].copy()
        X_va_fold_cb = X_cb_base.iloc[val_idx].copy()
        Xt_fold_cb = Xt_cb_base.copy()
        
        X_tr_fold_cat = X_cat_base.iloc[trn_idx].copy()
        X_va_fold_cat = X_cat_base.iloc[val_idx].copy()
        Xt_fold_cat = Xt_cat_base.copy()
        
        for k in INTERACTIONS:
            X_tr_fold_cb[k] = trn_te[k]; X_va_fold_cb[k] = val_te[k]; Xt_fold_cb[k] = test_te_fold[k]
            X_tr_fold_cat[k] = trn_te[k]; X_va_fold_cat[k] = val_te[k]; Xt_fold_cat[k] = test_te_fold[k]
            
        fold_features = list(X_tr_fold_cb.columns)
        
        # 1. CatBoost (Seed 42)
        t_m = time.time()
        cb1 = CatBoostClassifier(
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
        cb1.fit(X_tr_fold_cb, y_tr, eval_set=(X_va_fold_cb, y_va), cat_features=cats, use_best_model=True)
        pred_cb1 = cb1.predict_proba(X_va_fold_cb)[:, 1]
        oof_cb_s42[val_idx] = pred_cb1
        test_cb_s42 += cb1.predict_proba(Xt_fold_cb)[:, 1] / n_splits
        ll_cb1, auc_cb1 = evaluate_metrics(y_va, pred_cb1)
        print(f"  CatBoost (S42)  Fold {f_num}: LogLoss {ll_cb1:.5f} | AUC {auc_cb1:.5f} | Proxy {proxy(ll_cb1, auc_cb1):.5f} | Iter {cb1.get_best_iteration()} ({time.time()-t_m:.1f}s)", flush=True)
        
        # 2. CatBoost (Seed 100)
        t_m = time.time()
        cb2 = CatBoostClassifier(
            iterations=1600,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=3.0,
            loss_function='Logloss',
            eval_metric='Logloss',
            early_stopping_rounds=80,
            random_seed=100 + fold * 7,
            thread_count=3,
            verbose=False
        )
        cb2.fit(X_tr_fold_cb, y_tr, eval_set=(X_va_fold_cb, y_va), cat_features=cats, use_best_model=True)
        pred_cb2 = cb2.predict_proba(X_va_fold_cb)[:, 1]
        oof_cb_s100[val_idx] = pred_cb2
        test_cb_s100 += cb2.predict_proba(Xt_fold_cb)[:, 1] / n_splits
        ll_cb2, auc_cb2 = evaluate_metrics(y_va, pred_cb2)
        print(f"  CatBoost (S100) Fold {f_num}: LogLoss {ll_cb2:.5f} | AUC {auc_cb2:.5f} | Proxy {proxy(ll_cb2, auc_cb2):.5f} | Iter {cb2.get_best_iteration()} ({time.time()-t_m:.1f}s)", flush=True)
        
        # 2-Seed Blend for this fold
        pred_cb_seed_avg = 0.5 * (pred_cb1 + pred_cb2)
        ll_cb_avg, auc_cb_avg = evaluate_metrics(y_va, pred_cb_seed_avg)
        print(f"  >> CatBoost 2-Seed Blend Fold {f_num}: LogLoss {ll_cb_avg:.5f} | AUC {auc_cb_avg:.5f} | Proxy {proxy(ll_cb_avg, auc_cb_avg):.5f}", flush=True)

        # 3. LightGBM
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
        lgbm.fit(X_tr_fold_cat, y_tr, eval_set=[(X_va_fold_cat, y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
        pred_lgb = lgbm.predict_proba(X_va_fold_cat)[:, 1]
        oof_lgb[val_idx] = pred_lgb
        test_lgb += lgbm.predict_proba(Xt_fold_cat)[:, 1] / n_splits
        ll_lgb, auc_lgb = evaluate_metrics(y_va, pred_lgb)
        print(f"  LightGBM        Fold {f_num}: LogLoss {ll_lgb:.5f} | AUC {auc_lgb:.5f} | Proxy {proxy(ll_lgb, auc_lgb):.5f} | Iter {lgbm.best_iteration_} ({time.time()-t_m:.1f}s)", flush=True)
        
        # 4. XGBoost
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
        xg.fit(X_tr_fold_cat, y_tr, eval_set=[(X_va_fold_cat, y_va)], verbose=False)
        pred_xgb = xg.predict_proba(X_va_fold_cat)[:, 1]
        oof_xgb[val_idx] = pred_xgb
        test_xgb += xg.predict_proba(Xt_fold_cat)[:, 1] / n_splits
        ll_xgb, auc_xgb = evaluate_metrics(y_va, pred_xgb)
        print(f"  XGBoost         Fold {f_num}: LogLoss {ll_xgb:.5f} | AUC {auc_xgb:.5f} | Proxy {proxy(ll_xgb, auc_xgb):.5f} | Iter {xg.best_iteration} ({time.time()-t_m:.1f}s)", flush=True)

    print("\n[3/5] Overall 5-Fold OOF Metrics for Feature Set v8:", flush=True)
    oof_cb_avg = 0.5 * (oof_cb_s42 + oof_cb_s100)
    test_cb_avg = 0.5 * (test_cb_s42 + test_cb_s100)
    
    for name, oof in [
        ("CatBoost S42", oof_cb_s42),
        ("CatBoost S100", oof_cb_s100),
        ("CatBoost 2-Seed", oof_cb_avg),
        ("LightGBM v8", oof_lgb),
        ("XGBoost v8", oof_xgb)
    ]:
        ll, auc = evaluate_metrics(y_true, oof)
        print(f"  {name:16s} -> LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy Score: {proxy(ll, auc):.5f}", flush=True)
        
    # Save OOF arrays
    oof_dir = ROOT / "oof_v8"
    oof_dir.mkdir(exist_ok=True)
    np.save(oof_dir / "oof_cb_s42.npy", oof_cb_s42); np.save(oof_dir / "test_cb_s42.npy", test_cb_s42)
    np.save(oof_dir / "oof_cb_s100.npy", oof_cb_s100); np.save(oof_dir / "test_cb_s100.npy", test_cb_s100)
    np.save(oof_dir / "oof_cb_avg.npy", oof_cb_avg); np.save(oof_dir / "test_cb_avg.npy", test_cb_avg)
    np.save(oof_dir / "oof_lgb.npy", oof_lgb); np.save(oof_dir / "test_lgb.npy", test_lgb)
    np.save(oof_dir / "oof_xgb.npy", oof_xgb); np.save(oof_dir / "test_xgb.npy", test_xgb)
    
    # Standalone v8 Calibrated Blend
    def obj_v8(w):
        w1, w2, w3 = w
        p = (w1 * oof_cb_avg + w2 * oof_lgb + w3 * oof_xgb) / (w1 + w2 + w3)
        return log_loss(y_true, np.clip(p, 1e-15, 1.0 - 1e-15))
    res_v8 = minimize(obj_v8, [0.75, 0.20, 0.05], bounds=[(0, 1), (0, 1), (0, 1)], method="Nelder-Mead")
    w_v8 = res_v8.x / np.sum(res_v8.x)
    
    oof_v8_blend = w_v8[0] * oof_cb_avg + w_v8[1] * oof_lgb + w_v8[2] * oof_xgb
    test_v8_pred = w_v8[0] * test_cb_avg + w_v8[1] * test_lgb + w_v8[2] * test_xgb
    
    cf_v8 = np.zeros(len(y_true))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(oof_v8_blend, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_v8_blend[tr])[:, None], y_true[tr])
        cf_v8[va] = c.predict_proba(logit(oof_v8_blend[va])[:, None])[:, 1]
        
    cal_v8 = LogisticRegression(C=1e6).fit(logit(oof_v8_blend)[:, None], y_true)
    test_v8_cal = np.clip(cal_v8.predict_proba(logit(test_v8_pred)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_v8_cal, auc_v8_cal = evaluate_metrics(y_true, cf_v8)
    score_v8 = proxy(ll_v8_cal, auc_v8_cal)
    print(f"\nv8 Calibrated Standalone -> LogLoss: {ll_v8_cal:.5f} | ROC-AUC: {auc_v8_cal:.5f} | Proxy Score: {score_v8:.5f}", flush=True)

    # -------------------------------------------------------------
    # [4/5] Multi-Generation Master Blend across All Generations
    # (v5_cb, v6_cb, v7_cb_multi, v8_cb_multi, v8_lgb)
    # -------------------------------------------------------------
    print("\n[4/5] Solving Global Champion Super-Ensemble Optimization...", flush=True)
    oof_v5_cb = np.load(ROOT / "oof_v5/oof_cb.npy"); test_v5_cb = np.load(ROOT / "oof_v5/test_cb.npy")
    oof_v6_cb = np.load(ROOT / "oof_v6/oof_cb.npy"); test_v6_cb = np.load(ROOT / "oof_v6/test_cb.npy")
    oof_v7_cb = np.load(ROOT / "oof_v7/oof_cb_avg.npy"); test_v7_cb = np.load(ROOT / "oof_v7/test_cb_avg.npy")
    
    master_oofs = [oof_v5_cb, oof_v6_cb, oof_v7_cb, oof_cb_avg, oof_lgb]
    master_tests = [test_v5_cb, test_v6_cb, test_v7_cb, test_cb_avg, test_lgb]
    master_names = ["v5_cb", "v6_cb", "v7_cb_multi", "v8_cb_multi", "v8_lgb"]
    
    def obj_master(w):
        w = np.maximum(w, 0)
        w = w / np.sum(w)
        p = sum(w[i] * master_oofs[i] for i in range(len(w)))
        return log_loss(y_true, np.clip(p, 1e-15, 1 - 1e-15))
        
    res_m = minimize(obj_master, [0.10, 0.10, 0.25, 0.50, 0.05], method="Nelder-Mead")
    w_m = np.maximum(res_m.x, 0) / np.sum(np.maximum(res_m.x, 0))
    
    print("\nChampion Super-Ensemble Optimal Weights:")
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
    print(f"\nChampion Calibrated Super-Ensemble -> LogLoss: {ll_m_cal:.5f} | ROC-AUC: {auc_m_cal:.5f} | Proxy Score: {score_master:.5f}", flush=True)

    # -------------------------------------------------------------
    # [5/5] Export Submissions
    # -------------------------------------------------------------
    print("\n[5/5] Exporting Submissions & Provenance Metadata...", flush=True)
    
    common_meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "script_sha256": sha(__file__),
        "features_sha256": sha(ROOT / "src/features_v8.py"),
        "train_sha256": sha(ROOT / "data/raw/Train.csv"),
        "test_sha256": sha(ROOT / "data/raw/Test.csv"),
        "python": platform.python_version(),
        "catboost": "1.2.10",
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
        "n_features": len(fold_features),
        "total_seconds": round(time.time() - t_start, 1)
    }
    
    # 1. Standalone v8 Calibrated
    sub_path_v8 = ROOT / "submissions/sub_ensemble_v8_calibrated.csv"
    sub_v8 = pd.DataFrame({"ID": test_ids, "Target": test_v8_cal})
    sub_v8.to_csv(sub_path_v8, index=False)
    
    json_v8 = ROOT / "submissions/sub_ensemble_v8_calibrated.csv.json"
    rec_v8 = {
        **common_meta,
        "what": "Calibrated CatBoost (2-Seed) + LightGBM + XGBoost Ensemble on Feature Set v8 (OOF Target Encoding)",
        "weights": {"catboost_avg": round(float(w_v8[0]), 4), "lightgbm": round(float(w_v8[1]), 4), "xgboost": round(float(w_v8[2]), 4)},
        "oof_logloss_crossfit_calibrated": round(float(ll_v8_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_v8_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_v8), 5),
        "file_sha256": sha(sub_path_v8),
        "target_mean": round(float(test_v8_cal.mean()), 5),
        "target_min": round(float(test_v8_cal.min()), 6),
        "target_max": round(float(test_v8_cal.max()), 6)
    }
    json_v8.write_text(json.dumps(rec_v8, indent=2))
    print(f"Saved: {sub_path_v8.name}")
    print(f"  Mean: {test_v8_cal.mean():.4f} | Proxy Score: {score_v8:.5f}")
    
    # 2. Champion Super-Ensemble
    sub_path_champ = ROOT / "submissions/sub_champion_v8_super_ensemble.csv"
    sub_champ = pd.DataFrame({"ID": test_ids, "Target": test_master_cal})
    sub_champ.to_csv(sub_path_champ, index=False)
    
    json_champ = ROOT / "submissions/sub_champion_v8_super_ensemble.csv.json"
    rec_champ = {
        **common_meta,
        "what": "Champion Multi-Generation Super-Ensemble (v5 + v6 + v7 + v8 Multi-Seed) with Cross-Fitted Platt Calibration",
        "weights": {k: round(float(v), 4) for k, v in zip(master_names, w_m)},
        "oof_logloss_crossfit_calibrated": round(float(ll_m_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_m_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_master), 5),
        "file_sha256": sha(sub_path_champ),
        "target_mean": round(float(test_master_cal.mean()), 5),
        "target_min": round(float(test_master_cal.min()), 6),
        "target_max": round(float(test_master_cal.max()), 6)
    }
    json_champ.write_text(json.dumps(rec_champ, indent=2))
    print(f"Saved: {sub_path_champ.name}")
    print(f"  Mean: {test_master_cal.mean():.4f} | Proxy Score: {score_master:.5f}")
    
    print("\n" + "=" * 74, flush=True)
    print(f" CHAMPION PIPELINE COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)", flush=True)
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
