import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s_best = pd.read_csv(ROOT / "submissions/sub_grand_v456_super_ensemble.csv")["Target"].values
s_v7 = pd.read_csv(ROOT / "submissions/sub_ultimate_v7_multiseed_super_ensemble.csv")["Target"].values
s_gm9 = pd.read_csv(ROOT / "submissions/sub_grand_master_v9_super_ensemble.csv")["Target"].values
s_reg = pd.read_csv(ROOT / "submissions/sub_regularized_v7_multiseed_calibrated.csv")["Target"].values

print(f"Correlation (best LB vs GM9):       {np.corrcoef(s_best, s_gm9)[0, 1]:.5f}")
print(f"Correlation (best LB vs Reg v7):    {np.corrcoef(s_best, s_reg)[0, 1]:.5f}")
print(f"Correlation (v7 multi-seed vs GM9): {np.corrcoef(s_v7, s_gm9)[0, 1]:.5f}")
print(f"Correlation (Reg v7 vs GM9):        {np.corrcoef(s_reg, s_gm9)[0, 1]:.5f}")

# Differences summary
diff = np.abs(s_best - s_gm9)
print(f"Max abs diff (best LB vs GM9): {diff.max():.6f}")
print(f"Mean abs diff:                 {diff.mean():.6f}")
