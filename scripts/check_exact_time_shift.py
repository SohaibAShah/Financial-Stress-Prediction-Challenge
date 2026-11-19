import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')

train['cust_id'] = np.repeat(np.arange(10000), 4)
train['row_in_cust'] = np.tile(np.arange(4), 10000)

test['cust_id'] = np.repeat(np.arange(10000), 3)
test['row_in_cust'] = np.tile(np.arange(3), 10000)

for cid in range(3):
    print(f"\n================ CUSTOMER {cid} ================")
    c_tr = train[train['cust_id'] == cid]
    c_te = test[test['cust_id'] == cid]
    
    print("TRAIN (4 rows):")
    for r in range(4):
        bals = c_tr.iloc[r][[f'm{m}_daily_avg_bal' for m in range(1, 7)]].values.astype(float)
        target = c_tr.iloc[r]['liquidity_stress_next_30d']
        print(f"  Train row {r} (Target={target}): bals = {np.round(bals, 1)}")
        
    print("TEST (3 rows):")
    for r in range(3):
        bals = c_te.iloc[r][[f'm{m}_daily_avg_bal' for m in range(1, 7)]].values.astype(float)
        print(f"  Test row {r}: bals = {np.round(bals, 1)}")
