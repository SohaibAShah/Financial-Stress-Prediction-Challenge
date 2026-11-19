import pandas as pd
import numpy as np

f_pb = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_champion_calibrated_master.csv'
f_pure = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_pure_logit_slope_sharpened.csv'
f_v22 = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v22_logit_trinity_master.csv'

p_pb = pd.read_csv(f_pb)['Target'].values
p_pure = pd.read_csv(f_pure)['Target'].values
p_v22 = pd.read_csv(f_v22)['Target'].values

diff = np.abs(p_pure - p_pb)
print("Difference between Pure Slope Sharpened and XRGMMqBM:")
print(f"  Max diff  : {diff.max():.6f}")
print(f"  Mean diff : {diff.mean():.6f}")
print(f"  Rows with diff > 0.01: {(diff > 0.01).sum()}")
print(f"  Correlation: {np.corrcoef(p_pure, p_pb)[0, 1]:.8f}")
