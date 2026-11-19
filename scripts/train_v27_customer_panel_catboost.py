import pandas as pd
import numpy as np
import time
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

print("=" * 80)
print("  TRAINING CATBOOST WITH CUSTOMER-RELATIVE PANEL FEATURES (5-FOLD CV)  ")
print("=" * 80)
t0 = time.time()

# 1. Load Data
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

# Assign Customer IDs: each block of 4 in train, each block of 3 in test
train['cust_id'] = np.repeat(np.arange(10000), 4)
test['cust_id'] = np.repeat(np.arange(10000), 3)

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")

def compute_flows(df):
    f = lambda c: df[c].fillna(0).values.astype(float)
    flows = pd.DataFrame(index=df.index)
    for m in range(1, 7):
        flows[f'in_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in in_ch)
        flows[f'out_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in out_ch)
        flows[f'bal_m{m}'] = f(f"m{m}_daily_avg_bal")
    
    flows['in_rec3'] = (flows['in_m1'] + flows['in_m2'] + flows['in_m3']) / 3.0
    flows['out_rec3'] = (flows['out_m1'] + flows['out_m2'] + flows['out_m3']) / 3.0
    flows['net_rec3'] = flows['in_rec3'] - flows['out_rec3']
    flows['bal_rec3'] = (flows['bal_m1'] + flows['bal_m2'] + flows['bal_m3']) / 3.0
    flows['burn_rec3'] = (flows['out_rec3'] + 1.0) / (flows['in_rec3'] + 1.0)
    flows['runway_rec3'] = (flows['bal_m1'] + 1.0) / (flows['out_rec3'] + 1.0)
    flows['cust_id'] = df['cust_id']
    return flows

fl_tr = compute_flows(train)
fl_te = compute_flows(test)

full_fl = pd.concat([fl_tr.assign(is_train=1), fl_te.assign(is_train=0)], ignore_index=True)

# Customer Baselines across all 7 snapshots
cust_baselines = full_fl.groupby('cust_id').agg({
    'bal_m1': ['mean', 'max', 'std'],
    'bal_rec3': ['mean', 'max', 'std'],
    'in_rec3': ['mean', 'max', 'std'],
    'out_rec3': ['mean', 'max', 'std'],
    'net_rec3': ['mean', 'std'],
    'burn_rec3': ['mean', 'max'],
    'runway_rec3': ['mean', 'min']
})
cust_baselines.columns = [f"cust_{col[0]}_{col[1]}" for col in cust_baselines.columns]
cust_baselines = cust_baselines.reset_index()

fl_tr = fl_tr.merge(cust_baselines, on='cust_id', how='left')
fl_te = fl_te.merge(cust_baselines, on='cust_id', how='left')

def build_features(fl, df):
    feats = pd.DataFrame(index=df.index)
    
    # 1. Customer relative balance features
    feats['bal_m1_to_cust_mean'] = fl['bal_m1'] / (fl['cust_bal_m1_mean'] + 10.0)
    feats['bal_m1_to_cust_max'] = fl['bal_m1'] / (fl['cust_bal_m1_max'] + 10.0)
    feats['bal_m1_zscore'] = (fl['bal_m1'] - fl['cust_bal_m1_mean']) / (fl['cust_bal_m1_std'] + 10.0)
    feats['bal_drawdown_from_cust_max'] = (fl['cust_bal_m1_max'] - fl['bal_m1']) / (fl['cust_bal_m1_max'] + 10.0)
    
    # 2. Customer relative inflow features
    feats['in_rec3_to_cust_mean'] = fl['in_rec3'] / (fl['cust_in_rec3_mean'] + 10.0)
    feats['in_rec3_to_cust_max'] = fl['in_rec3'] / (fl['cust_in_rec3_max'] + 10.0)
    feats['in_rec3_zscore'] = (fl['in_rec3'] - fl['cust_in_rec3_mean']) / (fl['cust_in_rec3_std'] + 10.0)
    feats['in_drawdown_from_cust_max'] = (fl['cust_in_rec3_max'] - fl['in_rec3']) / (fl['cust_in_rec3_max'] + 10.0)
    
    # 3. Customer relative outflow features
    feats['out_rec3_to_cust_mean'] = fl['out_rec3'] / (fl['cust_out_rec3_mean'] + 10.0)
    feats['out_rec3_to_cust_max'] = fl['out_rec3'] / (fl['cust_out_rec3_max'] + 10.0)
    feats['out_rec3_zscore'] = (fl['out_rec3'] - fl['cust_out_rec3_mean']) / (fl['cust_out_rec3_std'] + 10.0)
    
    # 4. Customer relative net flow features
    feats['net_rec3_to_cust_inflow'] = fl['net_rec3'] / (fl['cust_in_rec3_mean'] + 10.0)
    feats['net_rec3_zscore'] = (fl['net_rec3'] - fl['cust_net_rec3_mean']) / (fl['cust_net_rec3_std'] + 10.0)
    feats['net_collapse_vs_cust_mean'] = fl['net_rec3'] - fl['cust_net_rec3_mean']
    
    # 5. Customer relative burn & runway
    feats['burn_rec3_to_cust_mean'] = fl['burn_rec3'] / (fl['cust_burn_rec3_mean'] + 0.1)
    feats['runway_rec3_to_cust_mean'] = fl['runway_rec3'] / (fl['cust_runway_rec3_mean'] + 0.1)
    
    # Raw dynamics from fl
    feats['bal_m1'] = fl['bal_m1']
    feats['in_rec3'] = fl['in_rec3']
    feats['out_rec3'] = fl['out_rec3']
    feats['net_rec3'] = fl['net_rec3']
    feats['burn_rec3'] = fl['burn_rec3']
    feats['runway_rec3'] = fl['runway_rec3']
    
    # Log transforms
    feats['log_bal_m1'] = np.log1p(np.maximum(0, fl['bal_m1']))
    feats['log_in_rec3'] = np.log1p(np.maximum(0, fl['in_rec3']))
    feats['log_out_rec3'] = np.log1p(np.maximum(0, fl['out_rec3']))
    
    # Domain profile
    feats['arpu'] = df['arpu'].fillna(df['arpu'].median())
    feats['activity_rate'] = df['x_90_d_activity_rate'].fillna(0)
    feats['segment'] = df['segment'].astype(str)
    feats['earning_pattern'] = df['earning_pattern'].astype(str)
    feats['region'] = df['region'].astype(str)
    
    return feats

X_tr = build_features(fl_tr, train)
X_te = build_features(fl_te, test)

# Load Pristine top250 data to combine with customer-relative features!
data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = data['X_tr_num']
X_te_base = data['X_te_num']

cat_cols = ['segment', 'earning_pattern', 'region']
num_cols = [c for c in X_tr.columns if c not in cat_cols]

# Combine base top250 features + new customer-relative features
X_tr_combined = pd.concat([pd.DataFrame(X_tr_base), X_tr[num_cols]], axis=1)
X_te_combined = pd.concat([pd.DataFrame(X_te_base), X_te[num_cols]], axis=1)
# string column names
X_tr_combined.columns = [str(c) for c in range(X_tr_combined.shape[1])]
X_te_combined.columns = [str(c) for c in range(X_te_combined.shape[1])]

for c in cat_cols:
    X_tr_combined[c] = X_tr[c].values
    X_te_combined[c] = X_te[c].values

print(f"Combined Feature Matrix: {X_tr_combined.shape} in {time.time()-t0:.1f}s")

# 5-Fold Stratified CV with CatBoost GPU
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y_true))
test_preds = np.zeros(len(X_te_combined))

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr_combined, y_true)):
    t_f = time.time()
    trn_pool = Pool(X_tr_combined.iloc[trn_idx], y_true[trn_idx], cat_features=cat_cols)
    val_pool = Pool(X_tr_combined.iloc[val_idx], y_true[val_idx], cat_features=cat_cols)
    test_pool = Pool(X_te_combined, cat_features=cat_cols)
    
    clf = CatBoostClassifier(
        iterations=3500,
        learning_rate=0.035,
        depth=6,
        l2_leaf_reg=4.0,
        loss_function='Logloss',
        eval_metric='Logloss',
        task_type='GPU',
        verbose=500,
        random_seed=42 + fold * 17
    )
    clf.fit(trn_pool, eval_set=val_pool, early_stopping_rounds=150, verbose=False)
    
    val_p = clf.predict_proba(val_pool)[:, 1]
    oof_preds[val_idx] = val_p
    test_preds += clf.predict_proba(test_pool)[:, 1] / 5.0
    
    f_ll = log_loss(y_true[val_idx], val_p)
    f_auc = roc_auc_score(y_true[val_idx], val_p)
    f_sc = 0.6 * (1.0 - f_ll / 0.595) + 0.4 * f_auc
    print(f"  Fold {fold+1}/5 ({time.time()-t_f:.1f}s) -> LogLoss: {f_ll:.5f} | AUC: {f_auc:.5f} | Score: {f_sc:.5f} (Best Iter: {clf.get_best_iteration()})")

tot_ll = log_loss(y_true, oof_preds)
tot_auc = roc_auc_score(y_true, oof_preds)
tot_sc = 0.6 * (1.0 - tot_ll / 0.595) + 0.4 * tot_auc

print("\n" + "=" * 80)
print(f"CATBOOST WITH CUSTOMER-RELATIVE PANEL FEATURES (5-FOLD OOF):")
print(f"  Log Loss   : {tot_ll:.5f}")
print(f"  ROC-AUC    : {tot_auc:.5f}")
print(f"  Zindi Score: {tot_sc:.5f}")
print("=" * 80)

# Save arrays
np.save(ROOT / 'oof_v27_cust_panel_cb.npy', oof_preds)
np.save(ROOT / 'test_v27_cust_panel_cb.npy', test_preds)
