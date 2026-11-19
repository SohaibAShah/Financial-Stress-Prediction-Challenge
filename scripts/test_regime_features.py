import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
target = "liquidity_stress_next_30d"
y = train[target].values

features = {}

# 1. Recent (m1..m3) vs Prior (m4..m6) daily balance
recent_bal = (train["m1_daily_avg_bal"] + train["m2_daily_avg_bal"] + train["m3_daily_avg_bal"]) / 3.0
prior_bal = (train["m4_daily_avg_bal"] + train["m5_daily_avg_bal"] + train["m6_daily_avg_bal"]) / 3.0
features["bal_recent_vs_prior_diff"] = recent_bal - prior_bal
features["bal_recent_vs_prior_ratio"] = recent_bal / (prior_bal + 10.0)

# 2. Recent vs Prior Net Flow
recent_flow = sum(train[f"m{i}_deposit_total_value"] - train[f"m{i}_withdraw_total_value"] for i in [1, 2, 3])
prior_flow = sum(train[f"m{i}_deposit_total_value"] - train[f"m{i}_withdraw_total_value"] for i in [4, 5, 6])
features["flow_recent_vs_prior_diff"] = recent_flow - prior_flow
features["flow_recent_negative_sum"] = recent_flow
features["consecutive_negative_flow_3m"] = (
    ((train["m1_deposit_total_value"] < train["m1_withdraw_total_value"]).astype(int)) +
    ((train["m2_deposit_total_value"] < train["m2_withdraw_total_value"]).astype(int)) +
    ((train["m3_deposit_total_value"] < train["m3_withdraw_total_value"]).astype(int))
)

# 3. Recent vs Prior Deposit & Withdraw Volume / Value
recent_dep_val = sum(train[f"m{i}_deposit_total_value"] for i in [1, 2, 3])
prior_dep_val = sum(train[f"m{i}_deposit_total_value"] for i in [4, 5, 6])
features["dep_val_recent_vs_prior_ratio"] = recent_dep_val / (prior_dep_val + 100.0)

recent_wdr_val = sum(train[f"m{i}_withdraw_total_value"] for i in [1, 2, 3])
prior_wdr_val = sum(train[f"m{i}_withdraw_total_value"] for i in [4, 5, 6])
features["wdr_val_recent_vs_prior_ratio"] = recent_wdr_val / (prior_wdr_val + 100.0)

# 4. Deposit agent count collapse
recent_dep_agents = sum(train[f"m{i}_deposit_agents"] for i in [1, 2, 3])
prior_dep_agents = sum(train[f"m{i}_deposit_agents"] for i in [4, 5, 6])
features["dep_agents_recent_vs_prior_ratio"] = recent_dep_agents / (prior_dep_agents + 0.1)

# 5. Burn Rate: Net Outflow in last 3 months divided by current balance
net_outflow_3m = np.maximum(0, recent_wdr_val - recent_dep_val)
features["cash_burn_months_runway"] = train["m1_daily_avg_bal"] / (net_outflow_3m / 3.0 + 100.0)

feat_df = pd.DataFrame(features)

print("--- REGIME CHANGE FEATURES CORRELATION WITH TARGET ---")
for c in feat_df.columns:
    corr = feat_df[c].corr(train[target])
    print(f"  {c:35s}: {corr:+.5f}")

# Check means by target class
print("\n--- Means by Target Class ---")
print(feat_df.groupby(train[target]).mean().T)
