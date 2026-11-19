import pandas as pd
import numpy as np

train = pd.read_csv("/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv")

print("--- 5 Stressed Customers (Target=1) ---")
stressed = train[train["liquidity_stress_next_30d"] == 1].head(5)
for idx, row in stressed.iterrows():
    bals = [row[f"m{m}_daily_avg_bal"] for m in range(1, 7)]
    deps = [row[f"m{m}_deposit_total_value"] for m in range(1, 7)]
    wids = [row[f"m{m}_withdraw_total_value"] for m in range(1, 7)]
    print(f"Customer {row['ID']}:")
    print("  daily_avg_bal:", bals)
    print("  deposit_val:  ", deps)
    print("  withdraw_val: ", wids)

print("\n--- 5 Non-Stressed Customers (Target=0) ---")
non_stressed = train[train["liquidity_stress_next_30d"] == 0].head(5)
for idx, row in non_stressed.iterrows():
    bals = [row[f"m{m}_daily_avg_bal"] for m in range(1, 7)]
    deps = [row[f"m{m}_deposit_total_value"] for m in range(1, 7)]
    wids = [row[f"m{m}_withdraw_total_value"] for m in range(1, 7)]
    print(f"Customer {row['ID']}:")
    print("  daily_avg_bal:", bals)
    print("  deposit_val:  ", deps)
    print("  withdraw_val: ", wids)
