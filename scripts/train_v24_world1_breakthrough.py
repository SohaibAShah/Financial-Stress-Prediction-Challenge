"""
V24 WORLD #1 BREAKTHROUGH PIPELINE:
- Combines Top 250 Pristine Features with 7 Empirical Bayes Nested Target Encodings
- Strictly nested 5-Fold Stratified Cross-Validation (zero leakage)
- Multi-seed bagging (Seeds: 42, 100, 2024)
- CatBoost Depth=6 + LightGBM + XGBoost
- Exact calibration to competition prior (mu* = 0.15235)
- Direct assault on World #1 (0.741386)
"""
import sys
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score

from catboost import CatBoostClassifier
import lightgbm as lgb
from lightgbm import LGBMClassifier
import xgboost as xgb
from xgboost import XGBClassifier

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

print("=" * 80, flush=True)
print("  V24 WORLD #1 BREAKTHROUGH PIPELINE: TOP-250 + NESTED COHORT TARGET ENCODING  ", flush=True)
print("=" * 80, flush=True)
t_start = time.time()

# 1. Load Data
print("\n[1/5] Loading Raw Data & Preprocessed Base Features...", flush=True)
train_df = pd.read_csv(ROOT / 'data/raw/Train.csv')
test_df = pd.read_csv(ROOT / 'data/raw/Test.csv')
target_col = 'liquidity_stress_next_30d'
y_true = train_df[target_col].values
test_ids = test_df['ID'].values

# Load Top 250 Base Numerical Features
data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = np.nan_to_num(data['X_tr_num'], nan=0.0, posinf=0.0, neginf=0.0)
X_te_base = np.nan_to_num(data['X_te_num'], nan=0.0, posinf=0.0, neginf=0.0)

print(f"Loaded Base Top 250 Features: Train {X_tr_base.shape}, Test {X_te_base.shape}", flush=True)

# 2. Construct Cohort Keys
print("\n[2/5] Constructing Cohort Keys for Empirical Bayes Target Encoding...", flush=True)

# Continuous feature bins for cohort discretization (using quantiles fit on train)
med_arpu = train_df['arpu'].median()
arpu_quantiles = np.quantile(train_df['arpu'].fillna(med_arpu), [0.2, 0.4, 0.6, 0.8])
bal6_quantiles = np.quantile(train_df['m6_daily_avg_bal'].fillna(0), [0.2, 0.4, 0.6, 0.8])
act_bins = [-0.01, 0.05, 0.20, 0.50, 1.01]

def get_cohort_keys(df):
    keys = {}
    arpu_s = df['arpu'].fillna(med_arpu)
    arpu_bin = np.digitize(arpu_s, arpu_quantiles).astype(str)
    
    bal6_s = df['m6_daily_avg_bal'].fillna(0)
    bal6_bin = np.digitize(bal6_s, bal6_quantiles).astype(str)
    
    act_s = df['x_90_d_activity_rate'].fillna(0)
    act_bin = pd.cut(act_s, bins=act_bins, labels=False).fillna(0).astype(int).astype(str)
    
    seg = df['segment'].astype(str).fillna('missing')
    earn = df['earning_pattern'].astype(str).fillna('missing')
    reg = df['region'].astype(str).fillna('missing')
    phone = df['smartphone'].astype(str).fillna('missing')
    gender = df['gender'].astype(str).fillna('missing')
    
    keys['te_bal6_seg'] = bal6_bin + '_' + seg
    keys['te_act_seg'] = act_bin + '_' + seg
    keys['te_arpu_seg'] = arpu_bin + '_' + seg
    keys['te_gender_seg'] = gender + '_' + seg
    keys['te_phone_seg'] = phone + '_' + seg
    keys['te_reg_seg'] = reg + '_' + seg
    keys['te_seg_earn'] = seg + '_' + earn
    return keys

tr_keys = get_cohort_keys(train_df)
te_keys = get_cohort_keys(test_df)
interaction_names = list(tr_keys.keys())
print(f"Generated {len(interaction_names)} Cohort Interactions: {interaction_names}", flush=True)

# 3. 5-Fold Stratified Cross-Validation with Strictly Nested Target Encoding
print("\n[3/5] Executing 5-Fold Stratified CV with Multi-Seed Bagging...", flush=True)
n_splits = 5
outer_skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
smoothing = 25.0
seeds = [42, 100, 2024]

# Model arrays
oof_cb = np.zeros(len(y_true), dtype=np.float64)
test_cb = np.zeros(len(test_ids), dtype=np.float64)

oof_lgb = np.zeros(len(y_true), dtype=np.float64)
test_lgb = np.zeros(len(test_ids), dtype=np.float64)

oof_xgb = np.zeros(len(y_true), dtype=np.float64)
test_xgb = np.zeros(len(test_ids), dtype=np.float64)

for fold, (trn_idx, val_idx) in enumerate(outer_skf.split(train_df, y_true)):
    f_num = fold + 1
    t_f = time.time()
    print(f"\n========================== FOLD {f_num} / {n_splits} ==========================", flush=True)
    
    y_tr, y_va = y_true[trn_idx], y_true[val_idx]
    global_mean_tr = float(y_tr.mean())
    
    # --- Strictly Nested Out-Of-Fold Target Encoding ---
    # Inner K-Fold for trn_idx to prevent in-sample target encoding bias
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + fold)
    te_tr = np.zeros((len(trn_idx), len(interaction_names)), dtype=np.float32)
    te_va = np.zeros((len(val_idx), len(interaction_names)), dtype=np.float32)
    te_test_fold = np.zeros((len(test_ids), len(interaction_names)), dtype=np.float32)
    
    # 1. Inner folds for trn_idx
    for in_trn, in_val in inner_skf.split(trn_idx, y_tr):
        for col_idx, col_name in enumerate(interaction_names):
            s_full = pd.Series(tr_keys[col_name])
            s_tr = s_full.iloc[trn_idx[in_trn]]
            y_in_tr = y_tr[in_trn]
            counts = s_tr.groupby(s_tr).count()
            sums = pd.Series(y_in_tr, index=s_tr.index).groupby(s_tr).sum()
            enc_map = (sums + smoothing * global_mean_tr) / (counts + smoothing)
            te_tr[in_val, col_idx] = s_full.iloc[trn_idx[in_val]].map(enc_map).fillna(global_mean_tr).values
            
    # 2. Entire trn_idx used to encode val_idx and test
    for col_idx, col_name in enumerate(interaction_names):
        s_full = pd.Series(tr_keys[col_name])
        s_tr = s_full.iloc[trn_idx]
        counts = s_tr.groupby(s_tr).count()
        sums = pd.Series(y_tr, index=s_tr.index).groupby(s_tr).sum()
        enc_map = (sums + smoothing * global_mean_tr) / (counts + smoothing)
        te_va[:, col_idx] = s_full.iloc[val_idx].map(enc_map).fillna(global_mean_tr).values
        te_test_fold[:, col_idx] = pd.Series(te_keys[col_name]).map(enc_map).fillna(global_mean_tr).values
        
    # Assembled Matrices for Fold
    X_f_tr = np.column_stack([X_tr_base[trn_idx], te_tr])
    X_f_va = np.column_stack([X_tr_base[val_idx], te_va])
    X_f_te = np.column_stack([X_te_base, te_test_fold])
    
    print(f"  Feature Matrix Assembled: Train {X_f_tr.shape}, Val {X_f_va.shape}, Test {X_f_te.shape}", flush=True)
    
    # -------------------------------------------------------------
    # Model 1: CatBoost Depth=6 (3 Seeds)
    # -------------------------------------------------------------
    cb_val_fold = np.zeros(len(val_idx), dtype=np.float64)
    cb_test_fold = np.zeros(len(test_ids), dtype=np.float64)
    
    for s in seeds:
        cb = CatBoostClassifier(
            iterations=1600,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=4.0,
            loss_function='Logloss',
            eval_metric='Logloss',
            early_stopping_rounds=70,
            random_seed=s + fold * 17,
            thread_count=4,
            verbose=False
        )
        cb.fit(X_f_tr, y_tr, eval_set=(X_f_va, y_va), use_best_model=True)
        cb_val_fold += cb.predict_proba(X_f_va)[:, 1] / len(seeds)
        cb_test_fold += cb.predict_proba(X_f_te)[:, 1] / len(seeds)
        
    oof_cb[val_idx] = cb_val_fold
    test_cb += cb_test_fold / n_splits
    cb_ll = log_loss(y_va, np.clip(cb_val_fold, 1e-6, 1.0 - 1e-6))
    cb_auc = roc_auc_score(y_va, cb_val_fold)
    cb_sc = 0.6 * (1.0 - cb_ll / 0.595) + 0.4 * cb_auc
    print(f"  [CatBoost 3-Seed] Fold {f_num} -> LogLoss: {cb_ll:.5f} | AUC: {cb_auc:.5f} | Proxy: {cb_sc:.5f}", flush=True)

    # -------------------------------------------------------------
    # Model 2: LightGBM (3 Seeds)
    # -------------------------------------------------------------
    lgb_val_fold = np.zeros(len(val_idx), dtype=np.float64)
    lgb_test_fold = np.zeros(len(test_ids), dtype=np.float64)
    
    for s in seeds:
        lgbm = LGBMClassifier(
            n_estimators=1600,
            learning_rate=0.035,
            num_leaves=35,
            reg_alpha=2.0,
            reg_lambda=8.0,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=s + fold * 23,
            n_jobs=4,
            verbose=-1
        )
        lgbm.fit(
            X_f_tr, y_tr,
            eval_set=[(X_f_va, y_va)],
            callbacks=[lgb.early_stopping(70, verbose=False)]
        )
        val_p = lgbm.predict_proba(X_f_va)[:, 1]
        lgb_val_fold += val_p / len(seeds)
        lgb_test_fold += lgbm.predict_proba(X_f_te)[:, 1] / len(seeds)
        
    oof_lgb[val_idx] = lgb_val_fold
    test_lgb += lgb_test_fold / n_splits
    lgb_ll = log_loss(y_va, np.clip(lgb_val_fold, 1e-6, 1.0 - 1e-6))
    lgb_auc = roc_auc_score(y_va, lgb_val_fold)
    lgb_sc = 0.6 * (1.0 - lgb_ll / 0.595) + 0.4 * lgb_auc
    print(f"  [LightGBM 3-Seed] Fold {f_num} -> LogLoss: {lgb_ll:.5f} | AUC: {lgb_auc:.5f} | Proxy: {lgb_sc:.5f}", flush=True)

    # -------------------------------------------------------------
    # Model 3: XGBoost (3 Seeds)
    # -------------------------------------------------------------
    xgb_val_fold = np.zeros(len(val_idx), dtype=np.float64)
    xgb_test_fold = np.zeros(len(test_ids), dtype=np.float64)
    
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
            random_state=s + fold * 31,
            n_jobs=4,
            tree_method='hist',
            eval_metric='logloss'
        )
        xgb_m.fit(
            X_f_tr, y_tr,
            eval_set=[(X_f_va, y_va)],
            verbose=False
        )
        xgb_val_fold += xgb_m.predict_proba(X_f_va)[:, 1] / len(seeds)
        xgb_test_fold += xgb_m.predict_proba(X_f_te)[:, 1] / len(seeds)
        
    oof_xgb[val_idx] = xgb_val_fold
    test_xgb += xgb_test_fold / n_splits
    xgb_ll = log_loss(y_va, np.clip(xgb_val_fold, 1e-6, 1.0 - 1e-6))
    xgb_auc = roc_auc_score(y_va, xgb_val_fold)
    xgb_sc = 0.6 * (1.0 - xgb_ll / 0.595) + 0.4 * xgb_auc
    print(f"  [XGBoost 3-Seed]  Fold {f_num} -> LogLoss: {xgb_ll:.5f} | AUC: {xgb_auc:.5f} | Proxy: {xgb_sc:.5f}", flush=True)

    # Fold Blend
    fold_blend = 0.50 * cb_val_fold + 0.30 * lgb_val_fold + 0.20 * xgb_val_fold
    b_ll = log_loss(y_va, np.clip(fold_blend, 1e-6, 1.0 - 1e-6))
    b_auc = roc_auc_score(y_va, fold_blend)
    b_sc = 0.6 * (1.0 - b_ll / 0.595) + 0.4 * b_auc
    print(f"  >>> Fold {f_num} Super-Blend -> LogLoss: {b_ll:.5f} | AUC: {b_auc:.5f} | PROXY: {b_sc:.5f} ({time.time()-t_f:.1f}s)", flush=True)

# 4. Overall 5-Fold Standalone Evaluation
print("\n" + "=" * 80, flush=True)
print("  V24 OVERALL 5-FOLD STANDALONE ARCHITECTURE RESULTS  ", flush=True)
print("=" * 80, flush=True)

for name, oof_arr in [("CatBoost Depth=6 (3-Seed)", oof_cb), ("LightGBM (3-Seed)", oof_lgb), ("XGBoost (3-Seed)", oof_xgb)]:
    m_ll = log_loss(y_true, np.clip(oof_arr, 1e-6, 1.0 - 1e-6))
    m_auc = roc_auc_score(y_true, oof_arr)
    m_sc = 0.6 * (1.0 - m_ll / 0.595) + 0.4 * m_auc
    print(f"  {name:30s} | LogLoss: {m_ll:.5f} | ROC-AUC: {m_auc:.5f} | Proxy: {m_sc:.5f}", flush=True)

# Save raw OOF and Test predictions
np.save(ROOT / 'oof_v24_te_catboost.npy', oof_cb)
np.save(ROOT / 'test_v24_te_catboost.npy', test_cb)
np.save(ROOT / 'oof_v24_te_lgb.npy', oof_lgb)
np.save(ROOT / 'test_v24_te_lgb.npy', test_lgb)
np.save(ROOT / 'oof_v24_te_xgb.npy', oof_xgb)
np.save(ROOT / 'test_v24_te_xgb.npy', test_xgb)
print("\nSaved all raw V24 OOF and Test numpy arrays.", flush=True)

# 5. Prior Calibration & Submissions
def calibrate_to_mean(preds, target_mean=0.15235):
    def f(delta):
        return expit(logit(np.clip(preds, 1e-6, 1.0 - 1e-6)) - delta).mean() - target_mean
    res = root_scalar(f, bracket=[-0.3, 0.3])
    return expit(logit(np.clip(preds, 1e-6, 1.0 - 1e-6)) - res.root)

# V24 Tri-Architecture Ensemble
v24_oof_super = 0.50 * oof_cb + 0.30 * oof_lgb + 0.20 * oof_xgb
v24_test_super = 0.50 * test_cb + 0.30 * test_lgb + 0.20 * test_xgb

v24_ll = log_loss(y_true, np.clip(v24_oof_super, 1e-6, 1.0 - 1e-6))
v24_auc = roc_auc_score(y_true, v24_oof_super)
v24_sc = 0.6 * (1.0 - v24_ll / 0.595) + 0.4 * v24_auc

print("\n" + "=" * 80, flush=True)
print(f"V24 TRI-ARCHITECTURE SUPER-ENSEMBLE (5-FOLD OOF):")
print(f"  Log Loss   : {v24_ll:.5f}")
print(f"  ROC-AUC    : {v24_auc:.5f}")
print(f"  Proxy Score: {v24_sc:.5f}")
print("=" * 80, flush=True)

test_v24_cal = calibrate_to_mean(v24_test_super, 0.15235)
test_cb_cal = calibrate_to_mean(test_cb, 0.15235)

# Load Champion Anchor (v22 Logit Trinity Master - Score 0.740259649)
sub_v22_path = ROOT / 'submissions/sub_champion_v22_logit_trinity_master.csv'
sub_v22 = pd.read_csv(sub_v22_path)['Target'].values

# Load 5WCp3NNT Anchor (Score 0.740259206)
sub_5WC_path = ROOT / 'submissions/sub_champion_v20_exact_parabolic_optimum_w28.csv'
sub_5WC = pd.read_csv(sub_5WC_path)['Target'].values

sub_dir = ROOT / 'submissions'
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')
desktop_dir.mkdir(parents=True, exist_ok=True)

# Submission 1: Pure V24 Tri-Architecture Ensemble (Calibrated)
sub1 = pd.DataFrame({'ID': test_ids, 'Target': test_v24_cal})
sub1_path = sub_dir / 'sub_champion_v24_pure_tri_ensemble.csv'
sub1.to_csv(sub1_path, index=False)
sub1.to_csv(desktop_dir / sub1_path.name, index=False)
print(f"\n[Saved Submission 1] {sub1_path.name}")
print(f"  min={sub1['Target'].min():.5f}, max={sub1['Target'].max():.5f}, mean={sub1['Target'].mean():.5f}")

# Submission 2: V24 Logit Synergy with Champion Anchor (60% V24 + 40% v22)
lgt_v24 = logit(np.clip(test_v24_cal, 1e-6, 1.0 - 1e-6))
lgt_v22 = logit(np.clip(sub_v22, 1e-6, 1.0 - 1e-6))
lgt_blend_6040 = 0.60 * lgt_v24 + 0.40 * lgt_v22
sub2_preds = calibrate_to_mean(expit(lgt_blend_6040), 0.15235)

sub2 = pd.DataFrame({'ID': test_ids, 'Target': sub2_preds})
sub2_path = sub_dir / 'sub_champion_v24_world1_master_synergy.csv'
sub2.to_csv(sub2_path, index=False)
sub2.to_csv(desktop_dir / sub2_path.name, index=False)
print(f"\n[Saved Submission 2] {sub2_path.name}")
print(f"  min={sub2['Target'].min():.5f}, max={sub2['Target'].max():.5f}, mean={sub2['Target'].mean():.5f}")

# Submission 3: V24 Pure CatBoost 3-Seed (Calibrated)
sub3 = pd.DataFrame({'ID': test_ids, 'Target': test_cb_cal})
sub3_path = sub_dir / 'sub_champion_v24_pure_catboost_3seed.csv'
sub3.to_csv(sub3_path, index=False)
sub3.to_csv(desktop_dir / sub3_path.name, index=False)
print(f"\n[Saved Submission 3] {sub3_path.name}")
print(f"  min={sub3['Target'].min():.5f}, max={sub3['Target'].max():.5f}, mean={sub3['Target'].mean():.5f}")

print("\n" + "=" * 80, flush=True)
print(f" V24 WORLD #1 PIPELINE COMPLETE IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min) ", flush=True)
print("=" * 80, flush=True)
