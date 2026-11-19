import pandas as pd
train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
print("Columns:", train.columns.tolist())
print("\nShape:", train.shape)
print("\nFirst row target:", train.iloc[0]['liquidity_stress_next_30d'])
