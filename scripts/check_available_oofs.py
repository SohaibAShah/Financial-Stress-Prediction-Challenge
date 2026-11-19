import os
import glob
import numpy as np

print("Available OOF and Test files:")
paths = sorted(glob.glob('/home/syed/PhD/Zindigi_Financial_Stress/oof*.npy') + 
               glob.glob('/home/syed/PhD/Zindigi_Financial_Stress/test*.npy') +
               glob.glob('/home/syed/PhD/Zindigi_Financial_Stress/oof_*/*.npy'))

for p in paths:
    rel_p = os.path.relpath(p, '/home/syed/PhD/Zindigi_Financial_Stress')
    try:
        arr = np.load(p)
        print(f"{rel_p:35s} | shape: {str(arr.shape):12s} | mean: {arr.mean():.5f} | min: {arr.min():.5f} | max: {arr.max():.5f}")
    except Exception as e:
        print(f"{rel_p:35s} | error: {e}")
