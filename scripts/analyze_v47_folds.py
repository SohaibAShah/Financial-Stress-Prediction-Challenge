import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_v47 = np.load(ROOT / 'oof_v47_cb_trajectory.npy')

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("=== V47 FOLD-BY-FOLD DETAILED AUDIT ===")
for fold, (trn_idx, val_idx) in enumerate(skf.split(train, y_true)):
    y_f = y_true[val_idx]
    p_f = oof_v47[val_idx]
    ll = log_loss(y_f, p_f)
    auc = roc_auc_score(y_f, p_f)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"Fold {fold+1}: LogLoss={ll:.5f} | AUC={auc:.5f} | Score={sc:.5f} | Val Positives={y_f.sum()} / {len(y_f)} ({y_f.mean():.4f})")
