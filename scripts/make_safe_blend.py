import pandas as pd
import numpy as np
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
test_ids = test_df["ID"].values

# Load best LB submission (PCccRCEe: 0.735847)
s_best = pd.read_csv(ROOT / "submissions/sub_grand_v456_super_ensemble.csv")["Target"].values

# Load new regularized multi-seed submission
s_reg = pd.read_csv(ROOT / "submissions/sub_regularized_v7_multiseed_calibrated.csv")["Target"].values

# Load multi-seed v7 submission (cMSbZE5j: 0.735659)
s_v7 = pd.read_csv(ROOT / "submissions/sub_ultimate_v7_multiseed_super_ensemble.csv")["Target"].values

# Safe Convex Blend: 70% Best LB + 15% Regularized + 15% v7 Multi-Seed
p_safe = 0.70 * s_best + 0.15 * s_reg + 0.15 * s_v7

out_path = ROOT / "submissions/sub_leaderboard_peak_conservative_blend.csv"
sub = pd.DataFrame({"ID": test_ids, "Target": p_safe})
sub.to_csv(out_path, index=False)

record = {
    "what": "Safe Conservative Blend anchoring 70% on Public LB Best (PCccRCEe: 0.735847) + 15% Regularized Multi-Seed + 15% v7 Multi-Seed",
    "weights": {"sub_grand_v456_best_lb": 0.70, "sub_regularized_v7": 0.15, "sub_ultimate_v7": 0.15},
    "file_sha256": sha(out_path),
    "target_mean": round(float(p_safe.mean()), 5),
    "target_min": round(float(p_safe.min()), 6),
    "target_max": round(float(p_safe.max()), 6)
}
(ROOT / "submissions/sub_leaderboard_peak_conservative_blend.csv.json").write_text(json.dumps(record, indent=2))

print("Created safe conservative blend:")
print(f"  File: {out_path.name}")
print(f"  Mean: {p_safe.mean():.5f} | Min: {p_safe.min():.5f} | Max: {p_safe.max():.5f}")
