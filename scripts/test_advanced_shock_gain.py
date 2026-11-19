import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values

data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = data['X_tr_num']
X_te_base = data['X_te_num']

# Assign customer IDs
train['cust_id'] = np.repeat(np.arange(10000), 4)
test['cust_id'] = np.repeat(np.arange(10000), 3)

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
all_ch = ("deposit", "received", "transfer_from_bank", "withdraw", "paybill", "merchantpay", "mm_send")

# Precompute customer baselines across all 7 observed snapshots
full = pd.concat([train.assign(is_train=1), test.assign(is_train=0)], ignore_index=True)

f_full = lambda c: full[c].fillna(0).values.astype(float)
full['in_rec3'] = (sum(f_full(f"m{m}_{c}_total_value") for c in in_ch for m in [1, 2, 3])) / 3.0
full['out_rec3'] = (sum(f_full(f"m{m}_{c}_total_value") for c in out_ch for m in [1, 2, 3])) / 3.0
full['bal_rec3'] = (f_full("m1_daily_avg_bal") + f_full("m2_daily_avg_bal") + f_full("m3_daily_avg_bal")) / 3.0

cust_baselines = full.groupby('cust_id').agg({
    'bal_rec3': ['mean', 'max', 'std'],
    'in_rec3': ['mean', 'max', 'std'],
    'out_rec3': ['mean', 'max', 'std']
})
cust_baselines.columns = [f"cust_{col[0]}_{col[1]}" for col in cust_baselines.columns]
cust_baselines = cust_baselines.reset_index()

train = train.merge(cust_baselines, on='cust_id', how='left')
test = test.merge(cust_baselines, on='cust_id', how='left')

def build_advanced_shock_features(df):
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

    # 1. Quarterly Balance Shocks
    feats['delta_log_bal_q1_q2'] = np.log1p(np.maximum(0, bal_rec3)) - np.log1p(np.maximum(0, bal_old3))
    feats['bal_m1_m6_log'] = np.log1p(np.maximum(0, f("m1_daily_avg_bal"))) - np.log1p(np.maximum(0, f("m6_daily_avg_bal")))
    feats['bal_m1_m2_log'] = np.log1p(np.maximum(0, f("m1_daily_avg_bal"))) - np.log1p(np.maximum(0, f("m2_daily_avg_bal")))
    feats['bal_drawdown_rec3'] = (np.maximum(f("m1_daily_avg_bal"), np.maximum(f("m2_daily_avg_bal"), f("m3_daily_avg_bal"))) - f("m1_daily_avg_bal")) / (bal_rec3 + 10.0)
    feats['bal_accel_123'] = f("m1_daily_avg_bal") - 2.0 * f("m2_daily_avg_bal") + f("m3_daily_avg_bal")

    # 2. Quarterly Cashflow Log Differences
    feats['delta_log_in_q1_q2'] = np.log1p(np.maximum(0, in_rec3)) - np.log1p(np.maximum(0, in_old3))
    feats['delta_log_out_q1_q2'] = np.log1p(np.maximum(0, out_rec3)) - np.log1p(np.maximum(0, out_old3))
    feats['net_flow_drop_q1_q2'] = (in_rec3 - out_rec3) - (in_old3 - out_old3)
    feats['burn_rec3'] = (out_rec3 + 1.0) / (in_rec3 + 1.0)
    feats['burn_old3'] = (out_old3 + 1.0) / (in_old3 + 1.0)
    feats['delta_burn_q1_q2'] = feats['burn_rec3'] - feats['burn_old3']
    feats['burn_log_ratio'] = np.log1p(feats['burn_rec3']) - np.log1p(feats['burn_old3'])
    feats['runway_m1_rec3'] = (f("m1_daily_avg_bal") + 1.0) / (out_rec3 + 10.0)

    # 3. Channel Specific Log Differences (Q1 vs Q2)
    for ch in all_ch:
        v_rec = (f(f"m1_{ch}_total_value") + f(f"m2_{ch}_total_value") + f(f"m3_{ch}_total_value")) / 3.0
        v_old = (f(f"m4_{ch}_total_value") + f(f"m5_{ch}_total_value") + f(f"m6_{ch}_total_value")) / 3.0
        feats[f'delta_log_{ch}_q1_q2'] = np.log1p(np.maximum(0, v_rec)) - np.log1p(np.maximum(0, v_old))
        feats[f'delta_log_{ch}_m1_m6'] = np.log1p(np.maximum(0, f(f"m1_{ch}_total_value"))) - np.log1p(np.maximum(0, f(f"m6_{ch}_total_value")))
        
        # Immediate concentration
        tot = f(f"m1_{ch}_total_value")
        hi = f(f"m1_{ch}_highest_amount")
        feats[f'conc_{ch}_m1'] = np.where(tot > 0, hi / (tot + 1.0), 0.0)

    # 4. Activity Decoupling
    active_days = f("x_90_d_activity_rate") * 90.0 + 1.0
    feats['inflow_per_active_day'] = in_rec3 / active_days
    feats['outflow_per_active_day'] = out_rec3 / active_days
    feats['bal_per_active_day'] = bal_rec3 / active_days

    # 5. Customer Personal Scale Baselines
    feats['bal_vs_cust_mean'] = bal_rec3 / (f('cust_bal_rec3_mean') + 10.0)
    feats['bal_vs_cust_max'] = bal_rec3 / (f('cust_bal_rec3_max') + 10.0)
    feats['bal_cust_zscore'] = (bal_rec3 - f('cust_bal_rec3_mean')) / (f('cust_bal_rec3_std') + 10.0)
    
    feats['in_vs_cust_mean'] = in_rec3 / (f('cust_in_rec3_mean') + 10.0)
    feats['in_vs_cust_max'] = in_rec3 / (f('cust_in_rec3_max') + 10.0)
    feats['in_cust_zscore'] = (in_rec3 - f('cust_in_rec3_mean')) / (f('cust_in_rec3_std') + 10.0)

    feats['out_vs_cust_mean'] = out_rec3 / (f('cust_out_rec3_mean') + 10.0)
    feats['out_vs_cust_max'] = out_rec3 / (f('cust_out_rec3_max') + 10.0)
    feats['out_cust_zscore'] = (out_rec3 - f('cust_out_rec3_mean')) / (f('cust_out_rec3_std') + 10.0)

    return feats

shocks_tr = build_advanced_shock_features(train)
shocks_te = build_advanced_shock_features(test)

print(f"Total engineered features: {shocks_tr.shape[1]}")

X_tr_aug = np.column_stack([X_tr_base, shocks_tr.values])
X_te_aug = np.column_stack([X_te_base, shocks_te.values])

# Evaluate Fold 1
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_tr_aug, y_true))

t0 = time.time()
cb = CatBoostClassifier(
    iterations=800,
    learning_rate=0.04,
    depth=6,
    l2_leaf_reg=4.0,
    loss_function='Logloss',
    eval_metric='Logloss',
    thread_count=6,
    random_seed=42,
    verbose=False
)
cb.fit(X_tr_aug[trn_idx], y_true[trn_idx], eval_set=(X_tr_aug[val_idx], y_true[val_idx]), early_stopping_rounds=60)
t_fit = time.time() - t0

p_val = cb.predict_proba(X_tr_aug[val_idx])[:, 1]
ll = log_loss(y_true[val_idx], p_val)
auc = roc_auc_score(y_true[val_idx], p_val)
sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc

print(f"\nFold 1 with Advanced Shock + Customer Baseline Features ({t_fit:.1f}s):")
print(f"  Best Iteration: {cb.get_best_iteration()}")
print(f"  Log Loss      : {ll:.5f}")
print(f"  ROC-AUC       : {auc:.5f}")
print(f"  Zindi Score   : {sc:.5f}")
