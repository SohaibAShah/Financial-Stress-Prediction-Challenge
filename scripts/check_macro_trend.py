import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

# Let's inspect the mean of deposits, withdrawals, balances for:
# Train row 0, 1, 2, 3
# Test row 0, 1, 2
print("Mean m1_deposit_total_value across row within customer:")
for r in range(4):
    print(f"Train row {r}: {train.iloc[r::4]['m1_deposit_total_value'].mean():.2f}")
for r in range(3):
    print(f"Test  row {r}: {test.iloc[r::3]['m1_deposit_total_value'].mean():.2f}")

print("\nMean m1_daily_avg_bal across row within customer:")
for r in range(4):
    print(f"Train row {r}: {train.iloc[r::4]['m1_daily_avg_bal'].mean():.2f}")
for r in range(3):
    print(f"Test  row {r}: {test.iloc[r::3]['m1_daily_avg_bal'].mean():.2f}")

print("\nTarget mean across the 4 train rows:")
for r in range(4):
    print(f"Train row {r} target mean: {train.iloc[r::4]['liquidity_stress_next_30d'].mean():.4f}")
