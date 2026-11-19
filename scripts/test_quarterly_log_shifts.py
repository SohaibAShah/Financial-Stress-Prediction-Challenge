import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path
import time

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = data['X_tr_num']
cat_cols = ['segment', 'region', 'gender', 'smartphone', 'earning_pattern']

# Engineer Quarterly Shift Log Features
in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: train[c].fillna(0).values.astype(float)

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

new_feats = pd.DataFrame(index=train.index)
new_feats['delta_log_bal_q1_q2'] = np.log1p(np.maximum(0, bal_rec3)) - np.log1p(np.maximum(0, bal_old3))
new_feats['delta_log_in_q1_q2'] = np.log1p(np.maximum(0, in_rec3)) - np.log1p(np.maximum(0, in_old3))
new_feats['delta_log_out_q1_q2'] = np.log1p(np.maximum(0, out_rec3)) - np.log1p(np.maximum(0, out_old3))
new_feats['net_flow_drop_q1_q2'] = (in_rec3 - out_rec3) - (in_old3 - out_old3)
new_feats['burn_expansion_q1_q2'] = ((out_rec3 + 1.0) / (in_rec3 + 1.0)) - ((out_old3 + 1.0) / (in_old3 + 1.0))

print(f"Engineered {new_feats.shape[1]} Quarterly Shift Features:")
for c in new_feats.columns:
    print(f"  {c:25s}: corr = {np.corrcoef(new_feats[c], y_true)[0, 1]:+.5f}")

# Combine with Top 250
X_combined = pd.concat([pd.DataFrame(X_tr_base), new_feats], axis=1)
X_combined.columns = [str(i) for i in range(X_combined.shape[1])]
for c in cat_cols:
    X_combined[c] = train[c].astype(str).fillna('MISSING')

print(f"\nTraining CatBoost Fold 1 on Combined {X_combined.shape} Features...")
t0 = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_combined, y_true))

trn_pool = Pool(X_combined.iloc[trn_idx], y_true[trn_idx], cat_features=cat_cols)
val_pool = Pool(X_combined.iloc[val_idx], y_true[val_idx], cat_features=cat_cols)

clf = CatBoostClassifier(
    iterations=1500,
    depth=6,
    learning_rate=0.035,
    l2_leaf_reg=5.0,
    task_type='GPU',
    eval_metric='Logloss',
    random_seed=42,
    early_stopping_rounds=70,
    verbose=False
)
clf.fit(trn_pool, eval_set=val_pool)

p_val = clf.predict_proba(val_pool)[:, 1]
ll = log_loss(y_true[val_idx], p_val)
auc = roc_auc_score(y_true[val_idx], p_val)
sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc

print(f"CatBoost + Q1/Q2 Log Shifts Fold 1: LL={ll:.5f}, AUC={auc:.5f}, Score={sc:.5f} (iter {clf.get_best_iteration()}) in {time.time()-t0:.1f}s")
