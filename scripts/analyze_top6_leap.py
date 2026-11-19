import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s_bt = pd.read_csv(ROOT / "submissions/sub_breakthrough_v9_super_ensemble.csv")["Target"].values
s_85 = pd.read_csv(ROOT / "submissions/sub_champion_v9_power_blend_85_15.csv")["Target"].values
s_65 = pd.read_csv(ROOT / "submissions/sub_champion_v9_conservative_anchor.csv")["Target"].values

print(f"Mean s_bt: {s_bt.mean():.5f} | Min: {s_bt.min():.5f} | Max: {s_bt.max():.5f}")
print(f"Mean s_85: {s_85.mean():.5f} | Min: {s_85.min():.5f} | Max: {s_85.max():.5f}")
print(f"Mean s_65: {s_65.mean():.5f} | Min: {s_65.min():.5f} | Max: {s_65.max():.5f}")

print(f"\nCorrelation (bt vs 85): {np.corrcoef(s_bt, s_85)[0, 1]:.6f}")
print(f"Correlation (85 vs 65): {np.corrcoef(s_85, s_65)[0, 1]:.6f}")

diff = np.abs(s_bt - s_85)
print(f"Max abs diff bt vs 85:  {diff.max():.6f}")
print(f"Mean abs diff bt vs 85: {diff.mean():.6f}")

# Look at leaderboard progression
# 65% v9 -> 0.738676 (LogLoss 0.228262, AUC 0.922141)
# 85% v9 -> 0.739005 (LogLoss 0.227996, AUC 0.922294)
# What is the slope?
# In moving from 65% to 85% (+20% v9 weight):
# Score gained: +0.000329
# LogLoss improved: -0.000266
# AUC gained: +0.000153
