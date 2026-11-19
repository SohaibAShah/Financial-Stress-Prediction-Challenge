import sys
from pathlib import Path
import pandas as pd
import numpy as np

sub_path = sys.argv[1] if len(sys.argv) > 1 else "submissions/sub_master_pl_super_ensemble.csv"
sub = pd.read_csv(sub_path)
test = pd.read_csv("data/raw/Test.csv")
sample = pd.read_csv("submissions/SampleSubmission.csv")

assert len(sub) == len(test) == len(sample) == 30000, "Row count mismatch!"
assert list(sub.columns) == ["ID", "Target"], f"Columns mismatch: {sub.columns.tolist()}"
assert (sub["ID"].values == test["ID"].values).all(), "ID sequence mismatch!"
assert not sub["Target"].isnull().any(), "Target contains nulls!"
assert sub["Target"].min() >= 0.0 and sub["Target"].max() <= 1.0, "Probabilities outside [0, 1]!"

print("=" * 60)
print(f" SUBMISSION INTEGRITY VERIFICATION: 100% SUCCESS")
print(f" File: {Path(sub_path).name}")
print("=" * 60)
print(f"Total Rows       : {len(sub):,}")
print(f"Columns          : {list(sub.columns)}")
print(f"Prob Min         : {sub['Target'].min():.6f}")
print(f"Prob Mean        : {sub['Target'].mean():.6f}")
print(f"Prob Max         : {sub['Target'].max():.6f}")
print(f"Prob Median      : {sub['Target'].median():.6f}")
print(f"Prob 10th Pctile : {np.percentile(sub['Target'], 10):.6f}")
print(f"Prob 90th Pctile : {np.percentile(sub['Target'], 90):.6f}")
print("Sample First 5 Rows:")
print(sub.head(5))

