import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')

# Check correlation matrix of m1_daily_avg_bal to m6_daily_avg_bal
bal_cols = [f'm{m}_daily_avg_bal' for m in range(1, 7)]
print("Correlation matrix of daily_avg_bal across 6 months:")
print(train[bal_cols].corr().to_string())

print("\nCorrelation matrix of withdraw_volume across 6 months:")
wd_cols = [f'm{m}_withdraw_volume' for m in range(1, 7)]
print(train[wd_cols].corr().to_string())

print("\nCorrelation matrix of deposit_volume across 6 months:")
dp_cols = [f'm{m}_deposit_volume' for m in range(1, 7)]
print(train[dp_cols].corr().to_string())
