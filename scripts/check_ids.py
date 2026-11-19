import pandas as pd
train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

print("First 12 Train IDs:")
print(train['ID'].head(12).tolist())

print("\nFirst 9 Test IDs:")
print(test['ID'].head(9).tolist())
