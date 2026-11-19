import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")

print(f"Train shape: {train.shape}, Test shape: {test.shape}")
target = "liquidity_stress_next_30d"

# List all column prefix categories
prefixes = set([c.split("_")[0] for c in train.columns if "_" in c])
print(f"Column prefixes: {sorted(prefixes)}")

# Group columns by semantic family
monthly_cols = [c for c in train.columns if any(f"m{i}" in c for i in range(1, 7))]
print(f"Total monthly columns across m1..m6: {len(monthly_cols)}")

# Inspect non-monthly columns
static_cols = [c for c in train.columns if c not in monthly_cols and c not in ("ID", target)]
print(f"Static / demographic columns ({len(static_cols)}): {static_cols}")

# Check correlations with target
numeric_cols = train.select_dtypes(include=[np.number]).columns
corrs = train[numeric_cols].apply(lambda s: s.corr(train[target])).sort_values()
print("\nTop 15 Most Negative Correlations with Target:")
print(corrs.head(15))
print("\nTop 15 Most Positive Correlations with Target:")
print(corrs.tail(16).iloc[:-1])  # exclude target itself
