import numpy as np
import pandas as pd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v6 import create_features_v6

train = pd.read_csv(ROOT / "data/raw/Train.csv", nrows=200)
test = pd.read_csv(ROOT / "data/raw/Test.csv", nrows=200)
full = pd.concat([train, test], axis=0, ignore_index=True)

tr_v6 = create_features_v6(train, ref_df=full)
te_v6 = create_features_v6(test, ref_df=full)

print("Train v6 shape:", tr_v6.shape)
print("Test v6 shape :", te_v6.shape)
diff = set(tr_v6.columns) - set(te_v6.columns)
print("Difference between train and test columns:", diff)
assert diff == {"liquidity_stress_next_30d"}, f"Unexpected diff: {diff}"

num_cols = tr_v6.select_dtypes(include=[np.number]).columns
null_cnt = tr_v6[num_cols].isnull().sum().sum()
inf_cnt = np.isinf(tr_v6[num_cols].values).sum()
print(f"Numeric nulls: {null_cnt}, Numeric infs: {inf_cnt}")
assert null_cnt == 0, "Nulls found in numeric columns!"
assert inf_cnt == 0, "Infs found in numeric columns!"
print("Feature Set v6 Unit Test PASSED!")
