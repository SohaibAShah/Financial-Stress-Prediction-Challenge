import pandas as pd
train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv', nrows=5)
print('Total columns in Train:', len(train.columns))
print('Columns:')
for col in train.columns:
    print(' ', col)
