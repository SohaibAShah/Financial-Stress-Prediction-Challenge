import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import log_loss, roc_auc_score

print("=" * 80)
print(" SYSTEMATIC RULE DISCOVERY ON TRAIN SET ")
print("=" * 80)

train = pd.read_csv("data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values

# Compute monthly aggregates for all 6 months
for m in range(1, 7):
    train[f"in_val_m{m}"] = train[f"m{m}_deposit_total_value"].fillna(0) + train[f"m{m}_received_total_value"].fillna(0) + train[f"m{m}_transfer_from_bank_total_value"].fillna(0)
    train[f"in_vol_m{m}"] = train[f"m{m}_deposit_volume"].fillna(0) + train[f"m{m}_received_volume"].fillna(0) + train[f"m{m}_transfer_from_bank_volume"].fillna(0)
    train[f"out_val_m{m}"] = train[f"m{m}_withdraw_total_value"].fillna(0) + train[f"m{m}_mm_send_total_value"].fillna(0) + train[f"m{m}_paybill_total_value"].fillna(0) + train[f"m{m}_merchantpay_total_value"].fillna(0)
    train[f"out_vol_m{m}"] = train[f"m{m}_withdraw_volume"].fillna(0) + train[f"m{m}_mm_send_volume"].fillna(0) + train[f"m{m}_paybill_volume"].fillna(0) + train[f"m{m}_merchantpay_volume"].fillna(0)
    train[f"bal_m{m}"] = train[f"m{m}_daily_avg_bal"].fillna(0)
    train[f"net_m{m}"] = train[f"in_val_m{m}"] - train[f"out_val_m{m}"]

# Now let's test specific financial rule hypotheses:
# Hypothesis 1: "Runway" depletion: Balance in M1 cannot cover 1 month (or k days) of outflows
# In mobile money, if daily_avg_bal < 30 * daily_outflow (i.e. bal_m1 < out_val_m1)
rules = {}

for m in [1, 2, 3]:
    rules[f"bal_m{m}_lt_out_val_m{m}"] = (train[f"bal_m{m}"] < train[f"out_val_m{m}"]).astype(int)
    rules[f"bal_m{m}_lt_0.5_out_m{m}"] = (train[f"bal_m{m}"] < 0.5 * train[f"out_val_m{m}"]).astype(int)
    rules[f"bal_m{m}_lt_0.1_out_m{m}"] = (train[f"bal_m{m}"] < 0.1 * train[f"out_val_m{m}"]).astype(int)
    rules[f"net_m{m}_negative"] = (train[f"net_m{m}"] < 0).astype(int)
    rules[f"in_val_m{m}_zero"] = (train[f"in_val_m{m}"] == 0).astype(int)
    rules[f"out_val_m{m}_zero"] = (train[f"out_val_m{m}"] == 0).astype(int)

# Multi-month runway
out_mean_3m = (train["out_val_m1"] + train["out_val_m2"] + train["out_val_m3"]) / 3.0
in_mean_3m = (train["in_val_m1"] + train["in_val_m2"] + train["in_val_m3"]) / 3.0
bal_mean_3m = (train["bal_m1"] + train["bal_m2"] + train["bal_m3"]) / 3.0

rules["bal_m1_lt_out_3m"] = (train["bal_m1"] < out_mean_3m).astype(int)
rules["bal_m1_lt_0.5_out_3m"] = (train["bal_m1"] < 0.5 * out_mean_3m).astype(int)
rules["bal_m1_lt_0.2_out_3m"] = (train["bal_m1"] < 0.2 * out_mean_3m).astype(int)
rules["bal_m1_lt_0.1_out_3m"] = (train["bal_m1"] < 0.1 * out_mean_3m).astype(int)
rules["bal_m1_lt_0.05_out_3m"] = (train["bal_m1"] < 0.05 * out_mean_3m).astype(int)
rules["net_3m_negative"] = (in_mean_3m < out_mean_3m).astype(int)
rules["burn_3m_gt_2"] = (out_mean_3m > 2 * in_mean_3m).astype(int)
rules["burn_3m_gt_5"] = (out_mean_3m > 5 * in_mean_3m).astype(int)
rules["burn_3m_gt_10"] = (out_mean_3m > 10 * in_mean_3m).astype(int)

# Balance trajectory
rules["bal_dropping_3m_consecutive"] = ((train["bal_m1"] < train["bal_m2"]) & (train["bal_m2"] < train["bal_m3"])).astype(int)
rules["bal_m1_lt_0.5_bal_m6"] = (train["bal_m1"] < 0.5 * train["bal_m6"]).astype(int)
rules["bal_m1_lt_0.2_bal_m6"] = (train["bal_m1"] < 0.2 * train["bal_m6"]).astype(int)

# Extreme balance drop + burn
rules["burn_gt_2_AND_bal_drop"] = ((out_mean_3m > 2 * in_mean_3m) & (train["bal_m1"] < train["bal_m3"])).astype(int)
rules["burn_gt_5_AND_bal_drop"] = ((out_mean_3m > 5 * in_mean_3m) & (train["bal_m1"] < train["bal_m3"])).astype(int)
rules["burn_gt_10_AND_bal_drop"] = ((out_mean_3m > 10 * in_mean_3m) & (train["bal_m1"] < train["bal_m3"])).astype(int)

# Segment-specific rules
for seg in ["HVC", "LVC", "MVC"]:
    rules[f"seg_{seg}_burn_gt_5"] = ((train["segment"] == seg) & (out_mean_3m > 5 * in_mean_3m)).astype(int)
    rules[f"seg_{seg}_burn_gt_10"] = ((train["segment"] == seg) & (out_mean_3m > 10 * in_mean_3m)).astype(int)

print(f"{'Rule Description':35s} | {'Matched (N)':12s} | {'Stress Rate':12s} | {'Recall':10s} | {'Precision':10s}")
print("-" * 88)
for r_name, r_arr in sorted(rules.items(), key=lambda x: (y[x[1] == 1].mean() if x[1].sum() > 0 else 0), reverse=True):
    cnt = r_arr.sum()
    if cnt == 0:
        continue
    pos = y[r_arr == 1].sum()
    rate = pos / cnt
    recall = pos / y.sum()
    print(f"{r_name:35s} | {cnt:6d} ({cnt/len(y)*100:4.1f}%) | {rate*100:5.2f}%       | {recall*100:5.2f}%    | {rate*100:5.2f}%")
