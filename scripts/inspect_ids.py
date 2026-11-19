import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

print('Train IDs:', train['ID'].head(10).tolist())
print('Test IDs: ', test['ID'].head(10).tolist())

# Check length and pattern of IDs
print('Train ID lengths:', train['ID'].str.len().unique())
print('Test ID lengths: ', test['ID'].str.len().unique())
print('Overlap between train and test IDs:', len(set(train['ID']).intersection(set(test['ID']))))

# Check if IDs have numbers or timestamps or hexadecimal
print('Sample IDs:')
print(train['ID'].sample(5, random_state=42).tolist())
