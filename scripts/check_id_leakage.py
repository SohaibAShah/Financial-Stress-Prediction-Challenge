import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')
y = train['liquidity_stress_next_30d'].values

# Check rolling mean of target by row index
train['row_idx'] = np.arange(len(train))
rolling_mean = train['liquidity_stress_next_30d'].rolling(1000).mean()
print("Rolling target mean across Train row index (min, max, mean):")
print(f"min: {rolling_mean.min():.4f}, max: {rolling_mean.max():.4f}, mean: {rolling_mean.mean():.4f}")
print(f"Correlation between row_idx and target: {np.corrcoef(train['row_idx'], y)[0, 1]:.5f}")

# Check if IDs sorted alphabetically correlate with target
train_sorted = train.sort_values('ID').reset_index(drop=True)
train_sorted['sorted_idx'] = np.arange(len(train_sorted))
print(f"Correlation between sorted ID idx and target: {np.corrcoef(train_sorted['sorted_idx'], train_sorted['liquidity_stress_next_30d'])[0, 1]:.5f}")
