import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path
import time

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

# Compute the new super features
bals = np.column_stack([train[f'm{m}_daily_avg_bal'].fillna(0).values for m in range(1, 7)])
m123 = np.mean(bals[:, :3], axis=1)
m456 = np.mean(bals[:, 3:], axis=1)
bal_trend_log_delta = np.log1p(np.maximum(m123, 0)) - np.log1p(np.maximum(m456, 0))

in_m = []
for m in range(1, 7):
    in_i = (train[f'm{m}_deposit_total_value'].fillna(0) + 
            train[f'm{m}_received_total_value'].fillna(0) + 
            train[f'm{m}_transfer_from_bank_total_value'].fillna(0)).values
    in_m.append(in_i)
in_mat = np.column_stack(in_m)
in_cv = np.std(in_mat, axis=1) / (np.mean(in_mat, axis=1) + 1.0)

out_m1 = (train['m1_withdraw_total_value'].fillna(0) + 
          train['m1_paybill_total_value'].fillna(0) + 
          train['m1_merchantpay_total_value'].fillna(0) + 
          train['m1_mm_send_total_value'].fillna(0)).values
net_cashflow_ratio_m1 = (in_m[0] - out_m1) / (in_m[0] + out_m1 + 1.0)

net_burn_m2 = (out_m1 - in_m[0]) / (np.maximum(bals[:, 0], 0) + 1.0)

# Check correlation with baseline OOFs
oof_cb = np.load(ROOT / 'oof_v19_cb_multicat_3seed.npy')
oof_neural = np.load(ROOT / 'oof_v38_grand_neural_meta.npy')

print("Evaluating feature importances with CatBoost on Fold 1...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(train, y))

# Add to train features
train['feat_bal_trend_log_delta'] = bal_trend_log_delta
train['feat_in_cv'] = in_cv
train['feat_net_cashflow_ratio_m1'] = net_cashflow_ratio_m1
train['feat_net_burn_m2'] = net_burn_m2

cat_cols = ['gender', 'region', 'smartphone', 'segment', 'earning_pattern']
for c in cat_cols:
    train[c] = train[c].astype(str).fillna('missing')
num_cols = [c for c in train.columns if c not in cat_cols + ['ID', 'liquidity_stress_next_30d']]

X_tr = train[num_cols + cat_cols].iloc[trn_idx]
y_tr = y[trn_idx]
X_val = train[num_cols + cat_cols].iloc[val_idx]
y_val = y[val_idx]

trn_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
val_pool = Pool(X_val, y_val, cat_features=cat_cols)

cb = CatBoostClassifier(iterations=800, learning_rate=0.04, depth=6, eval_metric='Logloss', random_seed=42, verbose=200, thread_count=4)
cb.fit(trn_pool, eval_set=val_pool, early_stopping_rounds=80)

preds = cb.predict_proba(val_pool)[:, 1]
ll = log_loss(y_val, preds)
auc = roc_auc_score(y_val, preds)
score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc

print(f"\nFold 1 Result with Super-Features:")
print(f"Log Loss: {ll:.5f} | ROC-AUC: {auc:.5f} | Score: {score:.5f}")

# Feature importances
imp = pd.Series(cb.get_feature_importance(), index=X_tr.columns).sort_values(ascending=False)
print("\nTop 15 Most Important Features in CatBoost:")
print(imp.head(15))
