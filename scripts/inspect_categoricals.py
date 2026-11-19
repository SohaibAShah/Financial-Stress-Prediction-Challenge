import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
test = pd.read_csv(ROOT / "data/raw/Test.csv")

cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
for c in cats:
    print(f"\n--- Feature: {c} ---")
    grp = train.groupby(c)["liquidity_stress_next_30d"].agg(["count", "mean"])
    print(grp)
