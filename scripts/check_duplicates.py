import pandas as pd

train = pd.read_csv('data/raw/Train.csv')
test = pd.read_csv('data/raw/Test.csv')

feat_cols = [c for c in train.columns if c not in ['ID', 'liquidity_stress_next_30d']]

print("Train shape:", train.shape)
print("Train unique rows (ignoring ID and target):", train[feat_cols].drop_duplicates().shape[0])

print("Test shape:", test.shape)
print("Test unique rows (ignoring ID):", test[feat_cols].drop_duplicates().shape[0])

# Overlap between Train and Test feature vectors
train_feats = train[feat_cols]
test_feats = test[feat_cols]
overlap = pd.merge(train_feats, test_feats, how='inner')
print("Feature rows shared between train and test:", overlap.shape[0])
