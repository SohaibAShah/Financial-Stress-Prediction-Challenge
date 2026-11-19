import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path
import time

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

t0 = time.time()
print("=" * 80)
print("  EVALUATING QUARTERLY SHOCK FEATURES WITH FAST 5-FOLD LIGHTGBM  ")
print("=" * 80)

# 1. Load Data
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values

data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = data['X_tr_num']
X_te_base = data['X_te_num']

# 2. Engineer Quarterly Shock Features
in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")

def build_shock_features(df):
    f = lambda c: df[c].fillna(0).values.astype(float)
    feats = pd.DataFrame(index=df.index)
    
    # 3-Month Aggregations
    in_rec3 = (sum(f(f"m1_{c}_total_value") for c in in_ch) + 
               sum(f(f"m2_{c}_total_value") for c in in_ch) + 
               sum(f(f"m3_{c}_total_value") for c in in_ch)) / 3.0
    out_rec3 = (sum(f(f"m1_{c}_total_value") for c in out_ch) + 
                sum(f(f"m2_{c}_total_value") for c in out_ch) + 
                sum(f(f"m3_{c}_total_value") for c in out_ch)) / 3.0
    in_old3 = (sum(f(f"m4_{c}_total_value") for c in in_ch) + 
               sum(f(f"m5_{c}_total_value") for c in in_ch) + 
               sum(f(f"m6_{c}_total_value") for c in in_ch)) / 3.0
    out_old3 = (sum(f(f"m4_{c}_total_value") for c in out_ch) + 
                sum(f(f"m5_{c}_total_value") for c in out_ch) + 
                sum(f(f"m6_{c}_total_value") for c in out_ch)) / 3.0

    bal_rec3 = (f("m1_daily_avg_bal") + f("m2_daily_avg_bal") + f("m3_daily_avg_bal")) / 3.0
    bal_old3 = (f("m4_daily_avg_bal") + f("m5_daily_avg_bal") + f("m6_daily_avg_bal")) / 3.0

    # Macro Log Differences (The Core Shocks)
    feats['delta_log_bal_q1_q2'] = np.log1p(np.maximum(0, bal_rec3)) - np.log1p(np.maximum(0, bal_old3))
    feats['delta_log_in_q1_q2'] = np.log1p(np.maximum(0, in_rec3)) - np.log1p(np.maximum(0, in_old3))
    feats['delta_log_out_q1_q2'] = np.log1p(np.maximum(0, out_rec3)) - np.log1p(np.maximum(0, out_old3))
    feats['net_flow_drop_q1_q2'] = (in_rec3 - out_rec3) - (in_old3 - out_old3)
    feats['burn_rec3'] = (out_rec3 + 1.0) / (in_rec3 + 1.0)
    feats['burn_old3'] = (out_old3 + 1.0) / (in_old3 + 1.0)
    feats['delta_burn_q1_q2'] = feats['burn_rec3'] - feats['burn_old3']
    feats['burn_log_ratio'] = np.log1p(feats['burn_rec3']) - np.log1p(feats['burn_old3'])
    
    # Balance Acceleration & Drawdown
    feats['bal_m1_over_m6_log'] = np.log1p(np.maximum(0, f("m1_daily_avg_bal"))) - np.log1p(np.maximum(0, f("m6_daily_avg_bal")))
    feats['bal_accel_123'] = f("m1_daily_avg_bal") - 2.0 * f("m2_daily_avg_bal") + f("m3_daily_avg_bal")
    feats['bal_drawdown_rec3'] = (np.maximum(f("m1_daily_avg_bal"), np.maximum(f("m2_daily_avg_bal"), f("m3_daily_avg_bal"))) - f("m1_daily_avg_bal")) / (bal_rec3 + 10.0)

    # Channel-Specific Shock Deltas
    for ch in ['deposit', 'withdraw', 'received', 'transfer_from_bank', 'paybill']:
        v1 = f(f"m1_{ch}_total_value")
        v6 = f(f"m6_{ch}_total_value")
        feats[f'delta_log_{ch}'] = np.log1p(np.maximum(0, v1)) - np.log1p(np.maximum(0, v6))
        
    return feats

shocks_tr = build_shock_features(train)
shocks_te = build_shock_features(test)

print(f"Computed {shocks_tr.shape[1]} shock features in {time.time()-t0:.1f}s")

# Encode categoricals as integers for LightGBM
cat_cols = ['segment', 'region', 'gender', 'smartphone', 'earning_pattern']
for c in cat_cols:
    shocks_tr[c] = train[c].astype('category').cat.codes
    shocks_te[c] = test[c].astype('category').cat.codes

# Experiment 1: Baseline LightGBM (Top 250 only)
print("\n--- Training Baseline 5-Fold LightGBM (Top 250 Base) ---")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_base = np.zeros(len(y_true))
for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr_base, y_true)):
    trn_data = lgb.Dataset(X_tr_base[trn_idx], label=y_true[trn_idx])
    val_data = lgb.Dataset(X_tr_base[val_idx], label=y_true[val_idx], reference=trn_data)
    
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.035,
        'num_leaves': 35,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'lambda_l2': 8.0,
        'verbosity': -1,
        'seed': 42 + fold
    }
    gbm = lgb.train(params, trn_data, num_boost_round=1200, valid_sets=[val_data],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_base[val_idx] = gbm.predict(X_tr_base[val_idx], num_iteration=gbm.best_iteration)

ll_base = log_loss(y_true, oof_base)
auc_base = roc_auc_score(y_true, oof_base)
sc_base = 0.6 * (1.0 - ll_base / 0.595) + 0.4 * auc_base
print(f"Base LightGBM 5-Fold: LogLoss={ll_base:.5f} | AUC={auc_base:.5f} | Score={sc_base:.5f}")

# Experiment 2: LightGBM with Quarterly Shock Features
X_tr_augmented = np.column_stack([X_tr_base, shocks_tr.values])
print(f"\n--- Training Augmented 5-Fold LightGBM (Top 250 + {shocks_tr.shape[1]} Shocks) ---")

oof_aug = np.zeros(len(y_true))
for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr_augmented, y_true)):
    trn_data = lgb.Dataset(X_tr_augmented[trn_idx], label=y_true[trn_idx])
    val_data = lgb.Dataset(X_tr_augmented[val_idx], label=y_true[val_idx], reference=trn_data)
    
    gbm = lgb.train(params, trn_data, num_boost_round=1200, valid_sets=[val_data],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_aug[val_idx] = gbm.predict(X_tr_augmented[val_idx], num_iteration=gbm.best_iteration)

ll_aug = log_loss(y_true, oof_aug)
auc_aug = roc_auc_score(y_true, oof_aug)
sc_aug = 0.6 * (1.0 - ll_aug / 0.595) + 0.4 * auc_aug

print(f"Augmented LightGBM 5-Fold: LogLoss={ll_aug:.5f} ({ll_aug-ll_base:+.5f}) | AUC={auc_aug:.5f} ({auc_aug-auc_base:+.5f}) | Score={sc_aug:.5f} ({sc_aug-sc_base:+.5f})")

# Feature Importance
imp = pd.Series(gbm.feature_importance(importance_type='gain'), index=[f"base_{i}" for i in range(X_tr_base.shape[1])] + list(shocks_tr.columns))
print("\nTop 15 Most Important Features in Augmented LightGBM:")
print(imp.sort_values(ascending=False).head(15))
