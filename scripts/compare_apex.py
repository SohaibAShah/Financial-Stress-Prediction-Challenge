import pandas as pd
import numpy as np

sub1 = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values
sub2 = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v22_tail_calibrated_apex.csv')['Target'].values

print("Sub 1 (Champion meFdK6Rs): mean =", sub1.mean(), "min =", sub1.min(), "max =", sub1.max())
print("Sub 2 (Tail calibrated):   mean =", sub2.mean(), "min =", sub2.min(), "max =", sub2.max())
print("Diff mean:", np.abs(sub1 - sub2).mean(), "max:", np.abs(sub1 - sub2).max())
print("Correlation:", np.corrcoef(sub1, sub2)[0, 1])
