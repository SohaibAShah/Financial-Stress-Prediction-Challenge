import pandas as pd

train = pd.read_csv('data/raw/Train.csv')
test = pd.read_csv('data/raw/Test.csv')

train_nulls = train.isnull().sum()
test_nulls = test.isnull().sum()

print("Train total nulls:", train_nulls.sum())
print("Test total nulls:", test_nulls.sum())

if train_nulls.sum() > 0:
    print("Train cols with nulls:\n", train_nulls[train_nulls > 0])
if test_nulls.sum() > 0:
    print("Test cols with nulls:\n", test_nulls[test_nulls > 0])
