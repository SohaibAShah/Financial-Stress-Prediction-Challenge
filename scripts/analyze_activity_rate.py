import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
target = "liquidity_stress_next_30d"

print("--- x_90_d_activity_rate summary ---")
print(train["x_90_d_activity_rate"].describe())

# Check correlation with target
print("Correlation with target:", train["x_90_d_activity_rate"].corr(train[target]))

# Check interaction with recent transaction volume
# In 90 days (m1, m2, m3), total transactions:
tot_vol_recent = sum(train[f"m{m}_deposit_volume"] + train[f"m{m}_withdraw_volume"] for m in [1, 2, 3])
tot_vol_prior = sum(train[f"m{m}_deposit_volume"] + train[f"m{m}_withdraw_volume"] for m in [4, 5, 6])

# Expected activity vs actual volume
# If activity rate is high but transaction volume is collapsing -> dormant/disengaged customer or stealth default!
expected_tx = train["x_90_d_activity_rate"] * 90.0
vol_gap = tot_vol_recent - expected_tx
vol_ratio = (tot_vol_recent + 1.0) / (expected_tx + 1.0)

print("\n--- Interaction Correlations ---")
print("Expected tx (rate * 90) corr:      ", expected_tx.corr(train[target]))
print("Actual recent volume (m1..m3) corr: ", tot_vol_recent.corr(train[target]))
print("Volume gap (actual - expected) corr:", vol_gap.corr(train[target]))
print("Volume ratio (actual / expected) corr:", vol_ratio.corr(train[target]))

# Activity rate collapse vs prior volume
vol_velocity = tot_vol_recent / (tot_vol_prior + 1.0)
act_vs_prior = train["x_90_d_activity_rate"] / (tot_vol_prior / 90.0 + 0.01)
print("Activity rate / prior tx per day corr:", act_vs_prior.corr(train[target]))
