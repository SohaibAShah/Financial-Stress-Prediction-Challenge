import numpy as np
import pandas as pd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v9 import create_features_v9

train = pd.read_csv(ROOT / "data/raw/Train.csv", nrows=100)
test = pd.read_csv(ROOT / "data/raw/Test.csv", nrows=100)
full = pd.concat([train, test], axis=0, ignore_index=True)

tr_v9 = create_features_v9(train, ref_df=full)
te_v9 = create_features_v9(test, ref_df=full)

print("Train v9 shape:", tr_v9.shape)
print("Test v9 shape :", te_v9.shape)
diff = set(tr_v9.columns) - set(te_v9.columns)
assert diff == {"liquidity_stress_next_30d"}, f"Unexpected diff: {diff}"

num_cols = tr_v9.select_dtypes(include=[np.number]).columns
null_cnt = tr_v9[num_cols].isnull().sum().sum()
inf_cnt = np.isinf(tr_v9[num_cols].values).sum()
print(f"Numeric nulls: {null_cnt}, Numeric infs: {inf_cnt}")
assert null_cnt == 0, "Nulls found in numeric columns!"
assert inf_cnt == 0, "Infs found in numeric columns!"
print("Feature Set v9 Unit Test PASSED!")
