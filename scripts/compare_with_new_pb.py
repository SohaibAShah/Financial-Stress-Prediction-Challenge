import pandas as pd
import numpy as np

f_new_pb = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v30_golden_synergy_pb_pure.csv'
f_trinity = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v30_trinity_refit_calibrated_master.csv'
f_pure_refit = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v30_pure_refit_monotonic_sharp.csv'

p_new_pb = pd.read_csv(f_new_pb)['Target'].values
p_trinity = pd.read_csv(f_trinity)['Target'].values
p_pure_refit = pd.read_csv(f_pure_refit)['Target'].values

print("=== Comparing with New PB (n4qFQ8yz = 0.740324599) ===")
print("p_new_pb mean   :", p_new_pb.mean())
print("p_trinity mean  :", p_trinity.mean())
print("p_pure_refit mean:", p_pure_refit.mean())

print("\nCorrelations:")
print("  new_pb vs trinity   :", np.corrcoef(p_new_pb, p_trinity)[0, 1])
print("  new_pb vs pure_refit:", np.corrcoef(p_new_pb, p_pure_refit)[0, 1])

print("\nMean absolute differences:")
print("  |new_pb - trinity|   :", np.mean(np.abs(p_new_pb - p_trinity)))
print("  |new_pb - pure_refit|:", np.mean(np.abs(p_new_pb - p_pure_refit)))
