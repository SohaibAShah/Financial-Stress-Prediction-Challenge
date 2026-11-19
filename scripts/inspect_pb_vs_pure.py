import pandas as pd
import numpy as np

f_champ = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v22_logit_trinity_master.csv'
f_pb = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_champion_calibrated_master.csv'
f_pure = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_pure_logit_slope_sharpened.csv'

p_champ = pd.read_csv(f_champ)['Target'].values
p_pb = pd.read_csv(f_pb)['Target'].values
p_pure = pd.read_csv(f_pure)['Target'].values

print("Correlation p_champ vs p_pb  :", np.corrcoef(p_champ, p_pb)[0, 1])
print("Correlation p_champ vs p_pure:", np.corrcoef(p_champ, p_pure)[0, 1])
print("Correlation p_pb vs p_pure   :", np.corrcoef(p_pb, p_pure)[0, 1])

diff_pb_pure = p_pb - p_pure
print("Mean diff (pb - pure):", diff_pb_pure.mean())
print("Max abs diff:", np.abs(diff_pb_pure).max())
print("Number of rows where p_pb > p_pure:", (p_pb > p_pure).sum())
print("Number of rows where p_pb < p_pure:", (p_pb < p_pure).sum())
