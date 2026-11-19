import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')
y = train['liquidity_stress_next_30d'].values

cat_cols = ['gender', 'region', 'smartphone', 'segment', 'earning_pattern']

print("=== CATEGORICAL COLUMNS ANALYSIS ===")
for col in cat_cols:
    tr_vals = train[col].value_counts(dropna=False)
    te_vals = test[col].value_counts(dropna=False)
    print(f"\nColumn: {col}")
    rates = train.groupby(col, dropna=False)['liquidity_stress_next_30d'].agg(['count', 'mean'])
    print(rates)

print("\n=== COMBINATIONS OF CATEGORICALS ===")
# Let's check group sizes and stress rates for (segment, earning_pattern, region)
cohorts = train.groupby(['segment', 'earning_pattern', 'smartphone', 'region'], dropna=False)['liquidity_stress_next_30d'].agg(['count', 'mean'])
print(f"Total distinct fine-grained cohorts: {len(cohorts)}")
print(cohorts.sort_values(by='count', ascending=False).head(15))
