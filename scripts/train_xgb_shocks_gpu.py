import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path
import time

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

t0 = time.time()
print("=" * 80)
print("  EVALUATING QUARTERLY SHOCK FEATURES WITH 5-FOLD XGBOOST GPU  ")
print("=" * 80)

# 1. Load Data
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = data['X_tr_num']
X_te_base = data['X_te_num']

# 2. Build Shock Features
in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")

def build_shock_features(df):
    f = lambda c: df[c].fillna(0).values.astype(float)
    feats = pd.DataFrame(index=df.index)
    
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

    feats['delta_log_bal_q1_q2'] = np.log1p(np.maximum(0, bal_rec3)) - np.log1p(np.maximum(0, bal_old3))
    feats['delta_log_in_q1_q2'] = np.log1p(np.maximum(0, in_rec3)) - np.log1p(np.maximum(0, in_old3))
    feats['delta_log_out_q1_q2'] = np.log1p(np.maximum(0, out_rec3)) - np.log1p(np.maximum(0, out_old3))
    feats['net_flow_drop_q1_q2'] = (in_rec3 - out_rec3) - (in_old3 - out_old3)
    feats['burn_rec3'] = (out_rec3 + 1.0) / (in_rec3 + 1.0)
    feats['burn_old3'] = (out_old3 + 1.0) / (in_old3 + 1.0)
    feats['delta_burn_q1_q2'] = feats['burn_rec3'] - feats['burn_old3']
    feats['burn_log_ratio'] = np.log1p(feats['burn_rec3']) - np.log1p(feats['burn_old3'])
    
    feats['bal_m1_over_m6_log'] = np.log1p(np.maximum(0, f("m1_daily_avg_bal"))) - np.log1p(np.maximum(0, f("m6_daily_avg_bal")))
    feats['bal_accel_123'] = f("m1_daily_avg_bal") - 2.0 * f("m2_daily_avg_bal") + f("m3_daily_avg_bal")
    feats['bal_drawdown_rec3'] = (np.maximum(f("m1_daily_avg_bal"), np.maximum(f("m2_daily_avg_bal"), f("m3_daily_avg_bal"))) - f("m1_daily_avg_bal")) / (bal_rec3 + 10.0)

    for ch in ['deposit', 'withdraw', 'received', 'transfer_from_bank', 'paybill']:
        v1 = f(f"m1_{ch}_total_value")
        v6 = f(f"m6_{ch}_total_value")
        feats[f'delta_log_{ch}'] = np.log1p(np.maximum(0, v1)) - np.log1p(np.maximum(0, v6))
        
    return feats

shocks_tr = build_shock_features(train)
shocks_te = build_shock_features(test)

cat_cols = ['segment', 'region', 'gender', 'smartphone', 'earning_pattern']
for c in cat_cols:
    shocks_tr[c] = train[c].astype('category').cat.codes
    shocks_te[c] = test[c].astype('category').cat.codes

X_tr_aug = np.column_stack([X_tr_base, shocks_tr.values])
X_te_aug = np.column_stack([X_te_base, shocks_te.values])

print(f"Augmented Matrix: {X_tr_aug.shape} in {time.time()-t0:.1f}s")

# Train XGBoost on GPU
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_xgb = np.zeros(len(y_true))
test_xgb = np.zeros(len(test_ids))

params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'tree_method': 'hist',
    'device': 'cuda',
    'max_depth': 6,
    'learning_rate': 0.035,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_lambda': 8.0,
    'random_state': 42
}

t_xgb = time.time()
for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr_aug, y_true)):
    dtrain = xgb.DMatrix(X_tr_aug[trn_idx], label=y_true[trn_idx])
    dval = xgb.DMatrix(X_tr_aug[val_idx], label=y_true[val_idx])
    dtest = xgb.DMatrix(X_te_aug)
    
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=1500,
        evals=[(dval, 'val')],
        early_stopping_rounds=70,
        verbose_eval=False
    )
    val_p = bst.predict(dval)
    oof_xgb[val_idx] = val_p
    test_xgb += bst.predict(dtest) / 5.0
    
    f_ll = log_loss(y_true[val_idx], val_p)
    f_auc = roc_auc_score(y_true[val_idx], val_p)
    f_sc = 0.6 * (1.0 - f_ll / 0.595) + 0.4 * f_auc
    print(f"Fold {fold+1} -> LogLoss: {f_ll:.5f} | AUC: {f_auc:.5f} | Score: {f_sc:.5f} (Best Iter: {bst.best_iteration})")

tot_ll = log_loss(y_true, oof_xgb)
tot_auc = roc_auc_score(y_true, oof_xgb)
tot_sc = 0.6 * (1.0 - tot_ll / 0.595) + 0.4 * tot_auc

print("\n" + "=" * 80)
print(f"AUGMENTED XGBOOST GPU 5-FOLD OOF ({time.time()-t_xgb:.1f}s):")
print(f"  Log Loss   : {tot_ll:.5f}")
print(f"  ROC-AUC    : {tot_auc:.5f}")
print(f"  Zindi Score: {tot_sc:.5f}")
print("=" * 80)

# Save arrays
np.save(ROOT / 'oof_v29_xgb_shocks.npy', oof_xgb)
np.save(ROOT / 'test_v29_xgb_shocks.npy', test_xgb)
