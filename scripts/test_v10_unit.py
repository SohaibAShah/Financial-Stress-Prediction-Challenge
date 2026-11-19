import numpy as np
import pandas as pd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v10 import create_features_v10

train = pd.read_csv(ROOT / "data/raw/Train.csv", nrows=100)
test = pd.read_csv(ROOT / "data/raw/Test.csv", nrows=100)
full = pd.concat([train, test], axis=0, ignore_index=True)

tr_v10 = create_features_v10(train, ref_df=full)
te_v10 = create_features_v10(test, ref_df=full)

print("Train v10 shape:", tr_v10.shape)
print("Test v10 shape :", te_v10.shape)
diff = set(tr_v10.columns) - set(te_v10.columns)
assert diff == {"liquidity_stress_next_30d"}, f"Unexpected diff: {diff}"

num_cols = tr_v10.select_dtypes(include=[np.number]).columns
null_cnt = tr_v10[num_cols].isnull().sum().sum()
inf_cnt = np.isinf(tr_v10[num_cols].values).sum()
print(f"Numeric nulls: {null_cnt}, Numeric infs: {inf_cnt}")
assert null_cnt == 0, "Nulls found in numeric columns!"
assert inf_cnt == 0, "Infs found in numeric columns!"
print("Feature Set v10 Unit Test PASSED!")
