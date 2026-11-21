import numpy as np

data = np.load('/home/syed/PhD/Zindigi_Financial_Stress/data/processed/top250_data.npz', allow_pickle=True)
for k in data.files:
    arr = data[k]
    print(f"Key: {k}, type: {type(arr)}, shape: {arr.shape if hasattr(arr, 'shape') else 'no shape'}, dtype: {arr.dtype if hasattr(arr, 'dtype') else 'no dtype'}")
