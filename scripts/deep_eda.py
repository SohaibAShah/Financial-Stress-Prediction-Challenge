import pandas as pd
import numpy as np

train = pd.read_csv('data/raw/Train.csv')
test = pd.read_csv('data/raw/Test.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")

target_col = 'liquidity_stress_next_30d'
print("\nTarget Distribution:")
print(train[target_col].value_counts(dropna=False))
print("Target Rate:", train[target_col].mean())

id_col = 'ID'
print(f"Unique Train IDs: {train[id_col].nunique()}")
print(f"Unique Test IDs: {test[id_col].nunique()}")
overlap = set(train[id_col]).intersection(set(test[id_col]))
print(f"ID overlap between Train and Test: {len(overlap)}")

# Categorical columns
feature_cols = [c for c in train.columns if c not in [id_col, target_col]]
cat_cols = [c for c in feature_cols if train[c].dtype == 'object']
num_cols = [c for c in feature_cols if train[c].dtype != 'object']
print(f"\nCategorical features ({len(cat_cols)}): {cat_cols}")
for c in cat_cols:
    print(f"\n--- {c} ---")
    print(f"Train unique: {train[c].nunique()}, Missing: {train[c].isnull().sum()} ({train[c].isnull().mean():.2%})")
    print(f"Test unique: {test[c].nunique()}, Missing: {test[c].isnull().sum()} ({test[c].isnull().mean():.2%})")
    print("Train top values:")
    print(train[c].value_counts(dropna=False).head(5))

# Check missing values overall
missing_train = train[feature_cols].isnull().sum()
cols_with_missing_train = missing_train[missing_train > 0]
print(f"\nFeatures with missing values in Train: {len(cols_with_missing_train)} / {len(feature_cols)}")
if len(cols_with_missing_train) > 0:
    print("Top 10 missing in train:")
    print(cols_with_missing_train.sort_values(ascending=False).head(10))

# Group features by month
months = ['m1', 'm2', 'm3', 'm4', 'm5', 'm6']
feature_prefixes = set()
for c in num_cols:
    for m in months:
        if c.startswith(f"{m}_"):
            feature_prefixes.add(c[len(m)+1:])
print(f"\nMonthly metrics detected ({len(feature_prefixes)}):")
for p in sorted(feature_prefixes):
    print(" -", p)
