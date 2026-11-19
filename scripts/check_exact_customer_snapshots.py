import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

# Look at Customer 0 (first 4 rows of train, first 3 rows of test)
# Compare columns across the 7 rows
print("=== Customer 0 (Rows 0..3 of Train, Rows 0..2 of Test) ===")
cols_to_check = ['m1_daily_avg_bal', 'm2_daily_avg_bal', 'm3_daily_avg_bal', 'm4_daily_avg_bal', 'm5_daily_avg_bal', 'm6_daily_avg_bal']
df_c0_tr = train.iloc[:4][cols_to_check].copy()
df_c0_te = test.iloc[:3][cols_to_check].copy()

df_c0_tr['dataset'] = 'train'
df_c0_tr['row_within_cust'] = [0, 1, 2, 3]
df_c0_tr['target'] = train.iloc[:4]['liquidity_stress_next_30d'].values

df_c0_te['dataset'] = 'test'
df_c0_te['row_within_cust'] = [4, 5, 6]
df_c0_te['target'] = np.nan

df_c0 = pd.concat([df_c0_tr, df_c0_te], ignore_index=True)
print(df_c0[['dataset', 'row_within_cust', 'target'] + cols_to_check])

# Look at Customer 1
print("\n=== Customer 1 (Rows 4..7 of Train, Rows 3..5 of Test) ===")
df_c1_tr = train.iloc[4:8][cols_to_check].copy()
df_c1_te = test.iloc[3:6][cols_to_check].copy()
df_c1_tr['dataset'] = 'train'
df_c1_tr['row_within_cust'] = [0, 1, 2, 3]
df_c1_tr['target'] = train.iloc[4:8]['liquidity_stress_next_30d'].values
df_c1_te['dataset'] = 'test'
df_c1_te['row_within_cust'] = [4, 5, 6]
df_c1_te['target'] = np.nan
df_c1 = pd.concat([df_c1_tr, df_c1_te], ignore_index=True)
print(df_c1[['dataset', 'row_within_cust', 'target'] + cols_to_check])
