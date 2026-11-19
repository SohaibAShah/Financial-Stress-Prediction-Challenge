import pandas as pd
import numpy as np
import itertools
from sklearn.tree import DecisionTreeClassifier

print("================================================================================")
print(" SEARCHING FOR NEAR-DETERMINISTIC / HIGH-PURITY RULES IN TRAIN DATA ")
print("================================================================================")

train = pd.read_csv("data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values
N = len(y)

# Build comprehensive dictionary of candidate structural variables
# Remember: M1 is most recent, M6 is oldest
f = lambda c: train[c].values.astype(float) if c in train.columns else np.zeros(N)

candidates = {}

# 1. Balances across all months
for m in range(1, 7):
    candidates[f"bal_m{m}"] = f(f"m{m}_daily_avg_bal")

# 2. Inflows & Outflows
for m in range(1, 7):
    in_m = f(f"m{m}_deposit_total_value") + f(f"m{m}_received_total_value") + f(f"m{m}_transfer_from_bank_total_value")
    out_m = f(f"m{m}_withdraw_total_value") + f(f"m{m}_mm_send_total_value") + f(f"m{m}_paybill_total_value") + f(f"m{m}_merchantpay_total_value")
    candidates[f"in_m{m}"] = in_m
    candidates[f"out_m{m}"] = out_m
    candidates[f"net_m{m}"] = in_m - out_m
    candidates[f"burn_m{m}"] = (out_m + 1.0) / (in_m + 1.0)
    candidates[f"runway_m{m}"] = (candidates[f"bal_m{m}"] + 1.0) / (out_m + 1.0)

# 3. Trajectory & Dynamics from M6 to M1
for m in range(1, 6):
    # m is more recent than m+1
    candidates[f"bal_drop_m{m+1}_to_m{m}"] = candidates[f"bal_m{m+1}"] - candidates[f"bal_m{m}"]
    candidates[f"bal_ratio_m{m}_over_m{m+1}"] = (candidates[f"bal_m{m}"] + 1.0) / (candidates[f"bal_m{m+1}"] + 1.0)
    candidates[f"out_ratio_m{m}_over_m{m+1}"] = (candidates[f"out_m{m}"] + 1.0) / (candidates[f"out_m{m+1}"] + 1.0)
    candidates[f"in_ratio_m{m}_over_m{m+1}"] = (candidates[f"in_m{m}"] + 1.0) / (candidates[f"in_m{m+1}"] + 1.0)

# Multi-month aggregations
candidates["bal_rec3"] = (candidates["bal_m1"] + candidates["bal_m2"] + candidates["bal_m3"]) / 3.0
candidates["bal_old3"] = (candidates["bal_m4"] + candidates["bal_m5"] + candidates["bal_m6"]) / 3.0
candidates["out_rec3"] = (candidates["out_m1"] + candidates["out_m2"] + candidates["out_m3"]) / 3.0
candidates["out_old3"] = (candidates["out_m4"] + candidates["out_old3" if "out_old3" in candidates else "out_m5"] + candidates["out_m6"]) / 3.0
candidates["in_rec3"] = (candidates["in_m1"] + candidates["in_m2"] + candidates["in_m3"]) / 3.0
candidates["in_old3"] = (candidates["in_m4"] + candidates["in_m5"] + candidates["in_m6"]) / 3.0

candidates["runway_rec3"] = (candidates["bal_m1"] + 1.0) / (candidates["out_rec3"] + 1.0)
candidates["runway_rec3_mean"] = (candidates["bal_rec3"] + 1.0) / (candidates["out_rec3"] + 1.0)
candidates["burn_rec3"] = (candidates["out_rec3"] + 1.0) / (candidates["in_rec3"] + 1.0)
candidates["net_rec3"] = candidates["in_rec3"] - candidates["out_rec3"]

candidates["bal_ratio_rec3_old3"] = (candidates["bal_rec3"] + 1.0) / (candidates["bal_old3"] + 1.0)
candidates["out_ratio_rec3_old3"] = (candidates["out_rec3"] + 1.0) / (candidates["out_old3"] + 1.0)
candidates["in_ratio_rec3_old3"] = (candidates["in_rec3"] + 1.0) / (candidates["in_old3"] + 1.0)

# Extrapolated Month 0 (target month) forecast based on linear trend of balance
# slope = (m1 - m3) / 2
slope_bal = (candidates["bal_m1"] - candidates["bal_m3"]) / 2.0
candidates["predicted_m0_bal"] = candidates["bal_m1"] + slope_bal
candidates["predicted_m0_runway"] = (np.maximum(0, candidates["predicted_m0_bal"]) + 1.0) / (candidates["out_rec3"] + 1.0)
candidates["predicted_m0_is_negative"] = (candidates["predicted_m0_bal"] <= 0).astype(float)

# Ratio of M1 balance to ARPU
candidates["bal_m1_over_arpu"] = (candidates["bal_m1"] + 1.0) / (f("arpu") + 10.0)
candidates["activity_rate"] = f("x_90_d_activity_rate")

print(f"Constructed {len(candidates)} structural candidate metrics.")

# Search for high purity splits:
# For each feature, scan 50 percentiles and find if any subset has:
# (a) Very high positive rate (e.g. > 60%, 70%, 80%) with N >= 100
# (b) Very low positive rate (e.g. < 2%, 1%) with N >= 1000

high_stress_rules = []
low_stress_rules = []

for name, arr in candidates.items():
    # Remove nans/infs
    clean_arr = np.nan_to_num(arr, nan=np.nanmedian(arr), posinf=np.nanmax(arr[np.isfinite(arr)]), neginf=np.nanmin(arr[np.isfinite(arr)]))
    
    thresholds = np.unique(np.quantile(clean_arr, np.linspace(0.01, 0.99, 99)))
    
    for th in thresholds:
        # Left split (<= th)
        mask_left = clean_arr <= th
        n_left = mask_left.sum()
        if n_left >= 100:
            rate_left = y[mask_left].mean()
            if rate_left >= 0.40:
                high_stress_rules.append((f"{name} <= {th:.4f}", n_left, rate_left))
            if rate_left <= 0.03 and n_left >= 500:
                low_stress_rules.append((f"{name} <= {th:.4f}", n_left, rate_left))
                
        # Right split (> th)
        mask_right = ~mask_left
        n_right = mask_right.sum()
        if n_right >= 100:
            rate_right = y[mask_right].mean()
            if rate_right >= 0.40:
                high_stress_rules.append((f"{name} > {th:.4f}", n_right, rate_right))
            if rate_right <= 0.03 and n_right >= 500:
                low_stress_rules.append((f"{name} > {th:.4f}", n_right, rate_right))

print("\n--- TOP HIGHEST STRESS RULES (Base Rate = 15.0%) ---")
high_stress_rules.sort(key=lambda x: (x[2], x[1]), reverse=True)
seen = set()
for r, n, rate in high_stress_rules[:25]:
    key = r.split()[0]
    if key not in seen:
        print(f"  {r:45s} | N = {n:6d} ({n/N*100:4.1f}%) | Stress Rate = {rate*100:5.2f}% (Lift: {rate/0.15:4.2f}x)")
        seen.add(key)

print("\n--- TOP LOWEST STRESS / SAFE RULES (Base Rate = 15.0%) ---")
low_stress_rules.sort(key=lambda x: (x[2], -x[1]))
seen = set()
for r, n, rate in low_stress_rules[:25]:
    key = r.split()[0]
    if key not in seen:
        print(f"  {r:45s} | N = {n:6d} ({n/N*100:4.1f}%) | Stress Rate = {rate*100:5.2f}% (Safe: {0.15/max(rate, 1e-4):4.1f}x)")
        seen.add(key)
