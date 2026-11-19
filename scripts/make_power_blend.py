import pandas as pd
import numpy as np
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
test_ids = test_df["ID"].values

s_bt = pd.read_csv(ROOT / "submissions/sub_breakthrough_v9_super_ensemble.csv")["Target"].values
s_prev = pd.read_csv(ROOT / "submissions/sub_leaderboard_peak_conservative_blend.csv")["Target"].values

# Power blend: 85% Breakthrough v9 + 15% Previous Anchor
p_85 = 0.85 * s_bt + 0.15 * s_prev

out_path = ROOT / "submissions/sub_champion_v9_power_blend_85_15.csv"
sub = pd.DataFrame({"ID": test_ids, "Target": p_85})
sub.to_csv(out_path, index=False)

record = {
    "what": "Power Blend: 85% Breakthrough v9 Super-Ensemble + 15% Proven Best Anchor (N4eQyUcw: 0.735892)",
    "weights": {"breakthrough_v9": 0.85, "anchor_prev": 0.15},
    "file_sha256": sha(out_path),
    "target_mean": round(float(p_85.mean()), 5),
    "target_min": round(float(p_85.min()), 6),
    "target_max": round(float(p_85.max()), 6)
}
(ROOT / "submissions/sub_champion_v9_power_blend_85_15.csv.json").write_text(json.dumps(record, indent=2))

print("Created Power Blend 85/15:")
print(f"  File: {out_path.name}")
print(f"  Mean: {p_85.mean():.5f} | Min: {p_85.min():.5f} | Max: {p_85.max():.5f}")
