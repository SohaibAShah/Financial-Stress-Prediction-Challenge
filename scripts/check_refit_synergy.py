import pandas as pd
import numpy as np

f_refit_syn = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_fullrefit_synergy_master.csv'
f_pb = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_champion_calibrated_master.csv'

p_refit_syn = pd.read_csv(f_refit_syn)['Target'].values
p_pb = pd.read_csv(f_pb)['Target'].values

print("p_refit_syn mean:", p_refit_syn.mean())
print("p_pb mean       :", p_pb.mean())
print("Correlation     :", np.corrcoef(p_refit_syn, p_pb)[0, 1])
print("Max diff        :", np.max(np.abs(p_refit_syn - p_pb)))
print("Mean diff       :", np.mean(np.abs(p_refit_syn - p_pb)))
