import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values
oof_v27 = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v27_cust_panel_cb.npy')

train['cust_id'] = np.repeat(np.arange(10000), 4)
train['snap_idx'] = np.tile(np.arange(4), 10000)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (trn_idx, val_idx) in enumerate(skf.split(train, y_true)):
    val_y = y_true[val_idx]
    val_p = oof_v27[val_idx]
    ll = log_loss(val_y, val_p)
    auc = roc_auc_score(val_y, val_p)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    
    # Check distribution of snapshots in this fold
    snaps = train.iloc[val_idx]['snap_idx'].value_counts().to_dict()
    print(f"Fold {fold+1}: LogLoss={ll:.5f}, AUC={auc:.5f}, Score={sc:.5f} | Snapshots in val: {snaps}")
