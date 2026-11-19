import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')

train['cust_id'] = np.repeat(np.arange(10000), 4)
train['t_step'] = np.tile(np.arange(4), 10000)

test['cust_id'] = np.repeat(np.arange(10000), 3)
test['t_step'] = np.tile(np.arange(3), 10000)

# Reshape train so we have customer x step for m1..m6 daily avg bal
for step in range(3):
    df_t0 = train[train['t_step'] == step].set_index('cust_id')
    df_t1 = train[train['t_step'] == step + 1].set_index('cust_id')
    
    # Check correlations between bal_m1..m6 at step and step+1
    print(f"\n--- Checking transition step {step} -> {step+1} ---")
    corr_matrix = np.zeros((6, 6))
    for i in range(1, 7):
        for j in range(1, 7):
            c = np.corrcoef(df_t0[f'm{i}_daily_avg_bal'].fillna(0), df_t1[f'm{j}_daily_avg_bal'].fillna(0))[0, 1]
            corr_matrix[i-1, j-1] = c
    
    corr_df = pd.DataFrame(corr_matrix, index=[f't{step}_m{i}' for i in range(1, 7)], columns=[f't{step+1}_m{j}' for j in range(1, 7)])
    print(corr_df.round(3))
