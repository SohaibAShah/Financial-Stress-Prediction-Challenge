import pandas as pd

train = pd.read_csv('data/raw/Train.csv')
test = pd.read_csv('data/raw/Test.csv')

cat_cols = [c for c in train.columns if c not in ['ID', 'liquidity_stress_next_30d'] and not pd.api.types.is_numeric_dtype(train[c])]
print("Actual categorical columns:", cat_cols)

for c in cat_cols:
    print(f"\nFeature: {c}")
    print(f"Train unique ({train[c].nunique()}): {train[c].value_counts(dropna=False).to_dict()}")
    print(f"Test unique ({test[c].nunique()}): {test[c].value_counts(dropna=False).to_dict()}")
    train_nulls = train[c].isnull().sum()
    test_nulls = test[c].isnull().sum()
    if train_nulls > 0 or test_nulls > 0:
        print(f"Nulls: Train={train_nulls}, Test={test_nulls}")
