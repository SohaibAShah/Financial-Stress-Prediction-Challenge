import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (trn_idx, val_idx) in enumerate(skf.split(train, y_true)):
    print(f"Fold {fold+1}:")
    print(f"  Val indices: min={val_idx.min()}, max={val_idx.max()}, mean={val_idx.mean():.1f}")
    print(f"  Val target rate: {y_true[val_idx].mean():.5f}")
    print(f"  Val mean balance m1: {train.iloc[val_idx]['m1_daily_avg_bal'].mean():.2f}")
    print(f"  Val mean withdraw m1: {train.iloc[val_idx]['m1_withdraw_total_value'].mean():.2f}")
    print(f"  Val mean deposit m1: {train.iloc[val_idx]['m1_deposit_total_value'].mean():.2f}")
