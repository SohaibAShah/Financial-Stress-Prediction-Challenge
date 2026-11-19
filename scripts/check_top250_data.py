import numpy as np
import pandas as pd

data = np.load('/home/syed/PhD/Zindigi_Financial_Stress/data/processed/top250_data.npz')
print("Keys:", data.files)
print("X_tr_num shape:", data['X_tr_num'].shape)
print("X_te_num shape:", data['X_te_num'].shape)
if 'feature_names' in data.files:
    print("Feature names:", data['feature_names'][:20])
else:
    print("No feature_names key")
