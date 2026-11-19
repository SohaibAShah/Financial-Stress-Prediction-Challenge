import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

train['snap'] = np.tile(np.arange(4), 10000)
test['snap'] = np.tile(np.arange(3), 10000) + 4

combined = pd.concat([train, test], ignore_index=True)

print("Mean of m1_daily_avg_bal across snapshots 0..6:")
print(combined.groupby('snap')['m1_daily_avg_bal'].mean())

print("\nMean of m1_paybill_volume across snapshots 0..6:")
print(combined.groupby('snap')['m1_paybill_volume'].mean())

print("\nMean of m1_merchantpay_volume across snapshots 0..6:")
print(combined.groupby('snap')['m1_merchantpay_volume'].mean())

print("\nMean of m1_withdraw_volume across snapshots 0..6:")
print(combined.groupby('snap')['m1_withdraw_volume'].mean())

print("\nTarget prevalence in Train snapshots 0..3:")
print(train.groupby('snap')['liquidity_stress_next_30d'].agg(['count', 'mean']))
