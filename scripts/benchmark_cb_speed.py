import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = data['X_tr_num']

print("X_tr_base shape:", X_tr_base.shape)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_tr_base, y_true))

# Benchmark CPU CatBoost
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
cb.fit(X_tr_base[trn_idx], y_true[trn_idx], eval_set=(X_tr_base[val_idx], y_true[val_idx]), early_stopping_rounds=60)
t_cpu = time.time() - t0
p_val = cb.predict_proba(X_tr_base[val_idx])[:, 1]
ll = log_loss(y_true[val_idx], p_val)
auc = roc_auc_score(y_true[val_idx], p_val)
sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc

print(f"CatBoost CPU 800 iter completed in {t_cpu:.1f}s | Best Iter: {cb.get_best_iteration()} | LL: {ll:.5f} | AUC: {auc:.5f} | Score: {sc:.5f}")
