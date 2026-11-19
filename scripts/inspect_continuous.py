import pandas as pd
import numpy as np

train = pd.read_csv("/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values

print("Demographic Correlations:")
for c in ["arpu", "age", "x_90_d_activity_rate"]:
    v = train[c].fillna(train[c].median()).values
    print(f"  {c:25s}: corr = {np.corrcoef(v, y)[0, 1]:+.4f}")

# Quantiles of age vs target
train["age_bin"] = pd.qcut(train["age"], q=5, duplicates="drop")
print("\nAge Bins vs Target Rate:")
print(train.groupby("age_bin")["liquidity_stress_next_30d"].agg(["count", "mean"]))

# Quantiles of ARPU vs target
train["arpu_bin"] = pd.qcut(train["arpu"], q=5, duplicates="drop")
print("\nARPU Bins vs Target Rate:")
print(train.groupby("arpu_bin")["liquidity_stress_next_30d"].agg(["count", "mean"]))

# Quantiles of 90d activity rate vs target
train["act_bin"] = pd.qcut(train["x_90_d_activity_rate"], q=5, duplicates="drop")
print("\n90d Activity Rate Bins vs Target Rate:")
print(train.groupby("act_bin")["liquidity_stress_next_30d"].agg(["count", "mean"]))
