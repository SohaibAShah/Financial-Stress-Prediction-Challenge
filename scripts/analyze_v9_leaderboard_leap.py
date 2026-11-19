import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s_bt = pd.read_csv(ROOT / "submissions/sub_breakthrough_v9_super_ensemble.csv")["Target"].values
s_anc = pd.read_csv(ROOT / "submissions/sub_champion_v9_conservative_anchor.csv")["Target"].values
s_prev = pd.read_csv(ROOT / "submissions/sub_leaderboard_peak_conservative_blend.csv")["Target"].values

print(f"Mean s_bt:   {s_bt.mean():.5f} | Min: {s_bt.min():.5f} | Max: {s_bt.max():.5f}")
print(f"Mean s_anc:  {s_anc.mean():.5f} | Min: {s_anc.min():.5f} | Max: {s_anc.max():.5f}")
print(f"Mean s_prev: {s_prev.mean():.5f} | Min: {s_prev.min():.5f} | Max: {s_prev.max():.5f}")

print(f"\nCorrelation (bt vs anc):  {np.corrcoef(s_bt, s_anc)[0, 1]:.5f}")
print(f"Correlation (bt vs prev): {np.corrcoef(s_bt, s_prev)[0, 1]:.5f}")
print(f"Correlation (anc vs prev):{np.corrcoef(s_anc, s_prev)[0, 1]:.5f}")

# Check difference
print(f"Max abs diff bt vs anc:   {np.max(np.abs(s_bt - s_anc)):.5f}")
print(f"Mean abs diff bt vs anc:  {np.mean(np.abs(s_bt - s_anc)):.5f}")
