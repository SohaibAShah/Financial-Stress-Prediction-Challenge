import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_xgb_shocks = np.load(ROOT / 'oof_v29_xgb_shocks.npy')

ll = log_loss(y_true, oof_xgb_shocks)
auc = roc_auc_score(y_true, oof_xgb_shocks)
sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc

print(f"XGBoost Shocks OOF: LogLoss={ll:.5f}, AUC={auc:.5f}, Score={sc:.5f}")
