import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values

f = lambda c: train[c].values.astype(float) if c in train.columns else np.zeros(len(train))

print("Testing Candidate v11 Feature Correlations with Target:")

# 1. Counterparty Concentration Ratios (highest / total)
for ch in ["paybill", "merchantpay", "withdraw", "mm_send", "received", "deposit"]:
    for m in [1, 2, 3]:
        hi = f(f"m{m}_{ch}_highest_amount")
        tot = f(f"m{m}_{ch}_total_value")
        conc = np.where(tot > 0, hi / (tot + 1.0), 0.0)
        corr = np.corrcoef(conc, y)[0, 1]
        if abs(corr) > 0.015:
            print(f"  {ch}_concentration_m{m:d} -> corr: {corr:+.4f}")

# Recent 90d average concentration
for ch in ["paybill", "withdraw", "mm_send", "received", "deposit"]:
    hi_3 = sum(f(f"m{m}_{ch}_highest_amount") for m in [1, 2, 3])
    tot_3 = sum(f(f"m{m}_{ch}_total_value") for m in [1, 2, 3])
    conc_3 = np.where(tot_3 > 0, hi_3 / (tot_3 + 1.0), 0.0)
    corr = np.corrcoef(conc_3, y)[0, 1]
    print(f"  {ch}_conc_recent3 -> corr: {corr:+.4f}")

# 2. Second Derivative (Curvature / Acceleration of Cash Depletion)
bal_accel = f("m1_daily_avg_bal") - 2 * f("m2_daily_avg_bal") + f("m3_daily_avg_bal")
corr = np.corrcoef(bal_accel, y)[0, 1]
print(f"  bal_curvature_m1_m2_m3 -> corr: {corr:+.4f}")

# 3. Formal Banking Dependency Ratios
bank_recent = sum(f(f"m{m}_transfer_from_bank_total_value") for m in [1, 2, 3])
inflow_recent = sum(f(f"m{m}_deposit_total_value") + f(f"m{m}_received_total_value") + f(f"m{m}_transfer_from_bank_total_value") for m in [1, 2, 3])
bank_share = bank_recent / (inflow_recent + 10.0)
corr = np.corrcoef(bank_share, y)[0, 1]
print(f"  bank_inflow_share_recent3 -> corr: {corr:+.4f}")
has_bank = (bank_recent > 0).astype(float)
corr = np.corrcoef(has_bank, y)[0, 1]
print(f"  has_bank_recent3 -> corr: {corr:+.4f}")
