import pandas as pd
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
test = pd.read_csv(ROOT / "data/raw/Test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Train columns:")
for col in train.columns:
    print(" ", col)
