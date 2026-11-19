import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
target = "liquidity_stress_next_30d"

pd.set_option("display.max_columns", 10)
pd.set_option("display.width", 1000)

flow_dict = {}
for m in [6, 5, 4, 3, 2, 1]:
    flow_dict[f"net_flow_m{m}"] = train[f"m{m}_deposit_total_value"] - train[f"m{m}_withdraw_total_value"]
flow_df = pd.DataFrame(flow_dict)
flow_df[target] = train[target]

print("\n--- NET FLOW TRAJECTORY FROM M6 DOWN TO M1 ---")
print(flow_df.groupby(target).mean())

bal_dict = {f"bal_m{m}": train[f"m{m}_daily_avg_bal"] for m in [6, 5, 4, 3, 2, 1]}
bal_df = pd.DataFrame(bal_dict)
bal_df[target] = train[target]

print("\n--- BALANCE TRAJECTORY FROM M6 DOWN TO M1 ---")
print(bal_df.groupby(target).mean())

# Check correlation of net_flow_m1 and flow delta
print("\n--- Correlation with Target ---")
for m in [6, 5, 4, 3, 2, 1]:
    corr = flow_df[f"net_flow_m{m}"].corr(train[target])
    print(f"net_flow_m{m} correlation: {corr:+.5f}")

flow_delta = flow_df["net_flow_m1"] - flow_df["net_flow_m6"]
print(f"\nNet flow collapse (m1 - m6) correlation: {flow_delta.corr(train[target]):+.5f}")
ratio_collapse = (flow_df["net_flow_m1"]) / (flow_df["net_flow_m6"].abs() + 100)
print(f"Net flow ratio collapse correlation: {ratio_collapse.corr(train[target]):+.5f}")
