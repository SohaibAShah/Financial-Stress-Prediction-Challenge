import pandas as pd

train = pd.read_csv('data/raw/Train.csv', nrows=10)
for col in ['gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'age', 'arpu', 'x_90_d_activity_rate']:
    if col in train.columns:
        print(f"{col}: dtype={train[col].dtype}, sample values={train[col].tolist()[:5]}")
