import pandas as pd
import numpy as np

train = pd.read_csv("/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values
f = lambda c: train[c].values.astype(float) if c in train.columns else np.zeros(len(train))

print("Testing Bank Transfer & Financial Resilience Signals:")
b_rec = sum(f(f"m{m}_transfer_from_bank_total_value") for m in [1, 2, 3])
b_old = sum(f(f"m{m}_transfer_from_bank_total_value") for m in [4, 5, 6])

print(f"  has_bank_recent  corr: {np.corrcoef((b_rec > 0).astype(float), y)[0, 1]:+.4f}")
print(f"  has_bank_old     corr: {np.corrcoef((b_old > 0).astype(float), y)[0, 1]:+.4f}")
print(f"  bank_stopped     corr: {np.corrcoef(((b_old > 0) & (b_rec == 0)).astype(float), y)[0, 1]:+.4f}")
print(f"  bank_ratio_rec_old corr: {np.corrcoef((b_rec + 1.0) / (b_old + 10.0), y)[0, 1]:+.4f}")
print(f"  bank_diff_rec_old  corr: {np.corrcoef(b_rec - b_old, y)[0, 1]:+.4f}")

# Bank volume counts
b_vol_rec = sum(f(f"m{m}_transfer_from_bank_volume") for m in [1, 2, 3])
b_vol_old = sum(f(f"m{m}_transfer_from_bank_volume") for m in [4, 5, 6])
print(f"  bank_vol_recent  corr: {np.corrcoef(b_vol_rec, y)[0, 1]:+.4f}")
print(f"  bank_vol_diff    corr: {np.corrcoef(b_vol_rec - b_vol_old, y)[0, 1]:+.4f}")

# Bank counterparty banks count
b_banks_rec = sum(f(f"m{m}_transfer_from_bank_banks") for m in [1, 2, 3])
print(f"  bank_banks_recent corr: {np.corrcoef(b_banks_rec, y)[0, 1]:+.4f}")
