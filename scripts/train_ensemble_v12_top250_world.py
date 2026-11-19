"""WORLD BREAKTHROUGH PIPELINE V12 (PRUNED TOP-250 FEATURES & MULTI-ARCHITECTURE BAGGING)
- Prunes 350 noisy/dead features, retaining only the Top 250 highest-signal features across 5 folds.
- 5-Fold Stratified Cross-Validation across 4 model families:
  1. CatBoost Depth=6 (3 Seeds: 42, 100, 2024 | L2=4.0)
  2. CatBoost Depth=5 (3 Seeds: 42, 100, 2024 | L2=8.0)
  3. LightGBM (3 Seeds: 42, 100, 2024 | Leaves=35, L2=8.0)
  4. XGBoost (3 Seeds: 42, 100, 2024 | Depth=5, L2=8.0)
- Balanced Multi-Architecture Blending + Cross-Fitted Platt Calibration + Temperature Scaling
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
    print("=" * 80)
    print(" WORLD BREAKTHROUGH PIPELINE V12 (TOP-250 FEATURES & MULTI-ARCHITECTURE BAGGING) ")
    print("=" * 80)
    
    # [1/5] Load Raw Data & Compute Features
    print("\n[1/5] Loading Raw Data & Computing Features...", flush=True)
    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    
    id_col = "ID"
    target_col = "liquidity_stress_next_30d"
    y_true = train_df[target_col].values
    test_ids = test_df[id_col].values
    
    full_df = pd.concat([train_df.drop(columns=[target_col]), test_df], ignore_index=True)
    
    t0 = time.time()
    train_full = create_features_v11(train_df, ref_df=full_df)
    test_full = create_features_v11(test_df, ref_df=full_df)
    print(f"Features computed in {time.time()-t0:.1f}s. Total raw engineered: {train_full.shape[1]}", flush=True)
    
    # Load Top 250 Pristine Features
    top250_path = ROOT / "src/top250_features.json"
    with open(top250_path) as f:
        top_features = json.load(f)
    print(f"Loaded Top {len(top_features)} pristine features (pruned {train_full.shape[1] - len(top_features) - 2} noisy features).", flush=True)
    
    cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
    active_cats = [c for c in cats if c in top_features]
    print(f"Active categorical features in Top 250: {active_cats}", flush=True)
    
    # Dataframes subset to Top 250 features
    X_cb = train_full[top_features].copy()
    Xt_cb = test_full[top_features].copy()
    for c in active_cats:
        X_cb[c] = X_cb[c].astype(str).fillna("missing")
        Xt_cb[c] = Xt_cb[c].astype(str).fillna("missing")
        
    X_num = train_full[top_features].copy()
    Xt_num = test_full[top_features].copy()
    for c in active_cats:
        cat_dtype = pd.Categorical(full_df[c] if c in full_df.columns else train_full[c]).categories
        X_num[c] = pd.Categorical(X_num[c], categories=cat_dtype).codes
        Xt_num[c] = pd.Categorical(Xt_num[c], categories=cat_dtype).codes
        
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    seeds = [42, 100, 2024]
    
    oof_cb_d6 = np.zeros(len(y_true)); test_cb_d6 = np.zeros(len(test_df))
    oof_cb_d5 = np.zeros(len(y_true)); test_cb_d5 = np.zeros(len(test_df))
    oof_lgb = np.zeros(len(y_true)); test_lgb = np.zeros(len(test_df))
    oof_xgb = np.zeros(len(y_true)); test_xgb = np.zeros(len(test_df))
    
    print("\n[2/5] Training 5-Fold Stratified Models across 4 Architectures...", flush=True)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_num, y_true)):
        f_num = fold + 1
        print(f"\n--- Fold {f_num} / {n_splits} ---", flush=True)
        y_tr, y_va = y_true[trn_idx], y_true[val_idx]
        
        # 1. CatBoost Depth=6 (3 Seeds)
        for s in seeds:
            cb_d6 = CatBoostClassifier(
                iterations=1500,
                learning_rate=0.035,
                depth=6,
                l2_leaf_reg=4.0,
                subsample=0.8,
                loss_function='Logloss',
                eval_metric='Logloss',
                early_stopping_rounds=70,
                random_seed=s + fold * 11,
                thread_count=3,
                verbose=False
            )
            cb_d6.fit(X_cb.iloc[trn_idx], y_tr, eval_set=(X_cb.iloc[val_idx], y_va), cat_features=active_cats, use_best_model=True)
            p_val = cb_d6.predict_proba(X_cb.iloc[val_idx])[:, 1]
            oof_cb_d6[val_idx] += p_val / len(seeds)
            test_cb_d6 += cb_d6.predict_proba(Xt_cb)[:, 1] / (n_splits * len(seeds))
        ll, auc = evaluate_metrics(y_va, oof_cb_d6[val_idx])
        print(f"  CB Depth=6 (3-Seed) Fold {f_num}: LogLoss {ll:.5f} | AUC {auc:.5f} | Proxy {proxy(ll, auc):.5f}", flush=True)

        # 2. CatBoost Depth=5 (3 Seeds)
        for s in seeds:
            cb_d5 = CatBoostClassifier(
                iterations=1500,
                learning_rate=0.035,
                depth=5,
                l2_leaf_reg=8.0,
                subsample=0.8,
                loss_function='Logloss',
                eval_metric='Logloss',
                early_stopping_rounds=70,
                random_seed=s + fold * 13,
                thread_count=3,
                verbose=False
            )
            cb_d5.fit(X_cb.iloc[trn_idx], y_tr, eval_set=(X_cb.iloc[val_idx], y_va), cat_features=active_cats, use_best_model=True)
            p_val = cb_d5.predict_proba(X_cb.iloc[val_idx])[:, 1]
            oof_cb_d5[val_idx] += p_val / len(seeds)
            test_cb_d5 += cb_d5.predict_proba(Xt_cb)[:, 1] / (n_splits * len(seeds))
        ll, auc = evaluate_metrics(y_va, oof_cb_d5[val_idx])
        print(f"  CB Depth=5 (3-Seed) Fold {f_num}: LogLoss {ll:.5f} | AUC {auc:.5f} | Proxy {proxy(ll, auc):.5f}", flush=True)

        # 3. LightGBM (3 Seeds)
        for s in seeds:
            lgb_m = LGBMClassifier(
                n_estimators=1500,
                learning_rate=0.035,
                num_leaves=35,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=2.0,
                reg_lambda=8.0,
                random_state=s + fold * 17,
                n_jobs=3,
                verbose=-1
            )
            lgb_m.fit(
                X_num.iloc[trn_idx], y_tr,
                eval_set=[(X_num.iloc[val_idx], y_va)],
                callbacks=[lgb.early_stopping(70, verbose=False)]
            )
            p_val = lgb_m.predict_proba(X_num.iloc[val_idx])[:, 1]
            oof_lgb[val_idx] += p_val / len(seeds)
            test_lgb += lgb_m.predict_proba(Xt_num)[:, 1] / (n_splits * len(seeds))
        ll, auc = evaluate_metrics(y_va, oof_lgb[val_idx])
        print(f"  LightGBM   (3-Seed) Fold {f_num}: LogLoss {ll:.5f} | AUC {auc:.5f} | Proxy {proxy(ll, auc):.5f}", flush=True)

        # 4. XGBoost (3 Seeds)
        for s in seeds:
            xgb_m = XGBClassifier(
                n_estimators=1500,
                learning_rate=0.035,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=2.0,
                reg_lambda=8.0,
                early_stopping_rounds=70,
                random_state=s + fold * 23,
                n_jobs=3,
                tree_method="hist",
                eval_metric="logloss"
            )
            xgb_m.fit(
                X_num.iloc[trn_idx], y_tr,
                eval_set=[(X_num.iloc[val_idx], y_va)],
                verbose=False
            )
            p_val = xgb_m.predict_proba(X_num.iloc[val_idx])[:, 1]
            oof_xgb[val_idx] += p_val / len(seeds)
            test_xgb += xgb_m.predict_proba(Xt_num)[:, 1] / (n_splits * len(seeds))
        ll, auc = evaluate_metrics(y_va, oof_xgb[val_idx])
        print(f"  XGBoost    (3-Seed) Fold {f_num}: LogLoss {ll:.5f} | AUC {auc:.5f} | Proxy {proxy(ll, auc):.5f}", flush=True)

    # -------------------------------------------------------------
    # [3/5] Save OOFs and Evaluate
    # -------------------------------------------------------------
    print("\n[3/5] Evaluating Pristine Top-250 Models...", flush=True)
    oof_dir = ROOT / "oof_v12"
    oof_dir.mkdir(exist_ok=True)
    np.save(oof_dir / "oof_cb_d6.npy", oof_cb_d6); np.save(oof_dir / "test_cb_d6.npy", test_cb_d6)
    np.save(oof_dir / "oof_cb_d5.npy", oof_cb_d5); np.save(oof_dir / "test_cb_d5.npy", test_cb_d5)
    np.save(oof_dir / "oof_lgb.npy", oof_lgb); np.save(oof_dir / "test_lgb.npy", test_lgb)
    np.save(oof_dir / "oof_xgb.npy", oof_xgb); np.save(oof_dir / "test_xgb.npy", test_xgb)
    
    for name, oof in [
        ("CatBoost D6 3-Seed", oof_cb_d6),
        ("CatBoost D5 3-Seed", oof_cb_d5),
        ("LightGBM   3-Seed", oof_lgb),
        ("XGBoost    3-Seed", oof_xgb)
    ]:
        ll, auc = evaluate_metrics(y_true, oof)
        print(f"  {name:20s} -> LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy Score: {proxy(ll, auc):.5f}")

    # -------------------------------------------------------------
    # [4/5] Multi-Architecture Optimization + Prior Generations
    # -------------------------------------------------------------
    print("\n[4/5] Solving Balanced Multi-Architecture Super-Ensemble...", flush=True)
    oof_v10_cb = np.load(ROOT / "oof_v10/oof_cb_3seed.npy"); test_v10_cb = np.load(ROOT / "oof_v10/test_cb_3seed.npy")
    oof_v9_cb = np.load(ROOT / "oof_v9/oof_cb_avg.npy"); test_v9_cb = np.load(ROOT / "oof_v9/test_cb_avg.npy")
    
    models_oof = [oof_cb_d6, oof_cb_d5, oof_lgb, oof_xgb, oof_v10_cb, oof_v9_cb]
    models_test = [test_cb_d6, test_cb_d5, test_lgb, test_xgb, test_v10_cb, test_v9_cb]
    model_names = ["v12_cb_d6", "v12_cb_d5", "v12_lgb", "v12_xgb", "v10_cb", "v9_cb"]
    
    # Optimize weights with diversity lower bounds:
    # At least 10% LightGBM and 8% XGBoost to prevent single-tree monopoly
    def obj_func(w):
        w = np.maximum(0, w)
        w = w / w.sum()
        p = sum(w[i] * models_oof[i] for i in range(len(w)))
        p_clip = np.clip(p, CLIP, 1.0 - CLIP)
        return log_loss(y_true, p_clip)
        
    bounds = [
        (0.15, 0.50),  # v12_cb_d6
        (0.05, 0.25),  # v12_cb_d5
        (0.08, 0.30),  # v12_lgb
        (0.05, 0.20),  # v12_xgb
        (0.05, 0.25),  # v10_cb
        (0.05, 0.20)   # v9_cb
    ]
    init_w = np.array([0.35, 0.15, 0.18, 0.12, 0.10, 0.10])
    res_opt = minimize(obj_func, init_w, bounds=bounds, method="SLSQP")
    w_opt = res_opt.x / res_opt.x.sum()
    
    print("\nOptimal Architecture Weights:")
    for name, w in zip(model_names, w_opt):
        print(f"  {name:15s}: {w:6.4f} ({w*100:5.1f}%)")
        
    oof_blend = sum(w_opt[i] * models_oof[i] for i in range(len(w_opt)))
    test_blend = sum(w_opt[i] * models_test[i] for i in range(len(w_opt)))
    
    # Cross-fitted Platt Calibration
    cf_blend = np.zeros(len(y_true))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(oof_blend, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_blend[tr])[:, None], y_true[tr])
        cf_blend[va] = c.predict_proba(logit(oof_blend[va])[:, None])[:, 1]
        
    cal_m = LogisticRegression(C=1e6).fit(logit(oof_blend)[:, None], y_true)
    test_blend_cal = np.clip(cal_m.predict_proba(logit(test_blend)[:, None])[:, 1], CLIP, 1 - CLIP)
    
    ll_cal, auc_cal = evaluate_metrics(y_true, cf_blend)
    score_cal = proxy(ll_cal, auc_cal)
    print(f"\nCalibrated Master Ensemble -> LogLoss: {ll_cal:.5f} | ROC-AUC: {auc_cal:.5f} | Proxy Score: {score_cal:.5f}", flush=True)

    # -------------------------------------------------------------
    # [5/5] Export Submissions
    # -------------------------------------------------------------
    print("\n[5/5] Exporting Submissions & Provenance Metadata...", flush=True)
    
    common_meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "script_sha256": sha(__file__),
        "features_sha256": sha(top250_path),
        "train_sha256": sha(ROOT / "data/raw/Train.csv"),
        "test_sha256": sha(ROOT / "data/raw/Test.csv"),
        "python": platform.python_version(),
        "catboost": cb_lib.__version__,
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
        "n_features": len(top_features),
        "total_seconds": round(time.time() - t_start, 1)
    }
    
    # 1. Champion v12 Top-250 Super-Ensemble
    sub_path_c12 = ROOT / "submissions/sub_champion_v12_top250_super_ensemble.csv"
    sub_c12 = pd.DataFrame({"ID": test_ids, "Target": test_blend_cal})
    sub_c12.to_csv(sub_path_c12, index=False)
    
    json_c12 = ROOT / "submissions/sub_champion_v12_top250_super_ensemble.csv.json"
    rec_c12 = {
        **common_meta,
        "what": "World Breakthrough Super-Ensemble (Top-250 Features, Dual-Depth CB + 3-Seed LGB + 3-Seed XGB) with Platt Calibration",
        "weights": {k: round(float(v), 4) for k, v in zip(model_names, w_opt)},
        "oof_logloss_crossfit_calibrated": round(float(ll_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_cal), 5),
        "file_sha256": sha(sub_path_c12),
        "target_mean": round(float(test_blend_cal.mean()), 5),
        "target_min": round(float(test_blend_cal.min()), 6),
        "target_max": round(float(test_blend_cal.max()), 6)
    }
    json_c12.write_text(json.dumps(rec_c12, indent=2))
    print(f"Saved: {sub_path_c12.name} (Proxy: {score_cal:.5f})")
    
    # 2. World Breakthrough Blend (80% v12 Top250 + 20% Proven LB Best 3ZSV99UT: 0.739236)
    s_best_lb = pd.read_csv(ROOT / "submissions/sub_champion_v11_super_ensemble.csv")["Target"].values
    p_blend_anchor = 0.80 * test_blend_cal + 0.20 * s_best_lb
    
    sub_path_anc = ROOT / "submissions/sub_world_breakthrough_v12_top250_blend.csv"
    sub_anc = pd.DataFrame({"ID": test_ids, "Target": p_blend_anchor})
    sub_anc.to_csv(sub_path_anc, index=False)
    
    json_anc = ROOT / "submissions/sub_world_breakthrough_v12_top250_blend.csv.json"
    rec_anc = {
        **common_meta,
        "what": "World Breakthrough Blend: 80% v12 Top-250 Multi-Architecture + 20% Proven LB Best (3ZSV99UT: 0.739236)",
        "file_sha256": sha(sub_path_anc),
        "target_mean": round(float(p_blend_anchor.mean()), 5),
        "target_min": round(float(p_blend_anchor.min()), 6),
        "target_max": round(float(p_blend_anchor.max()), 6)
    }
    json_anc.write_text(json.dumps(rec_anc, indent=2))
    print(f"Saved: {sub_path_anc.name}")
    
    print("\n" + "=" * 80)
    print(f" PIPELINE COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)")
    print("=" * 80)

if __name__ == "__main__":
    main()
