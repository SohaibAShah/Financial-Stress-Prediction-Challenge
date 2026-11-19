import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

print("Checking uniqueness of columns:")
for col in ['arpu', 'x_90_d_activity_rate', 'age']:
    print(f"{col}: train nunique={train[col].nunique()}, test nunique={test[col].nunique()}")

# Are arpu and activity_rate customer-level fixed attributes?
# Check how many distinct values of arpu exist in train
print("arpu value counts top 10:")
print(train['arpu'].value_counts().head(10))
print("activity_rate value counts top 10:")
print(train['x_90_d_activity_rate'].value_counts().head(10))
