import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path
import time

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

# Load raw train and test
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values

data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_num = data['X_tr_num']
cat_cols = ['segment', 'region', 'gender', 'smartphone', 'earning_pattern']

df_base = pd.DataFrame(X_tr_num, columns=[f'num_{i}' for i in range(X_tr_num.shape[1])])
for c in cat_cols:
    df_base[c] = train[c].astype(str).fillna('MISSING')

# Quick 2-fold comparison on same split
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(df_base, y_true))

print("Training Model A: Base top250 (Fold 1)...")
t0 = time.time()
trn_pool_A = Pool(df_base.iloc[trn_idx], y_true[trn_idx], cat_features=cat_cols)
val_pool_A = Pool(df_base.iloc[val_idx], y_true[val_idx], cat_features=cat_cols)

clf_A = CatBoostClassifier(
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
clf_A.fit(trn_pool_A, eval_set=val_pool_A)
p_val_A = clf_A.predict_proba(val_pool_A)[:, 1]
ll_A = log_loss(y_true[val_idx], p_val_A)
auc_A = roc_auc_score(y_true[val_idx], p_val_A)
sc_A = 0.6 * (1.0 - ll_A / 0.595) + 0.4 * auc_A
print(f"Model A (Base) Fold 1: LL={ll_A:.5f}, AUC={auc_A:.5f}, Score={sc_A:.5f} (iter {clf_A.get_best_iteration()}) in {time.time()-t0:.1f}s")
