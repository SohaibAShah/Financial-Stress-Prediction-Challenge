import pandas as pd
from pathlib import Path

desktop = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')
files = [
    "sub_apex_v26_champion_calibrated_master.csv",
    "sub_apex_v26_champion_conservative_sharp.csv",
    "sub_apex_v26_fullrefit_synergy_master.csv",
    "sub_apex_v26_pure_logit_slope_sharpened.csv"
]

for fn in files:
    df = pd.read_csv(desktop / fn)
    assert df.shape == (30000, 2), f"Bad shape: {df.shape}"
    assert list(df.columns) == ["ID", "Target"], f"Bad columns: {df.columns}"
    assert df["Target"].isna().sum() == 0, "Nulls found!"
    assert (df["Target"] >= 0.0).all() and (df["Target"] <= 1.0).all(), "Bounds violated!"
    print(f"VERIFIED: {fn:45s} | rows: {len(df)} | mean: {df['Target'].mean():.5f} | min: {df['Target'].min():.5f} | max: {df['Target'].max():.5f}")
