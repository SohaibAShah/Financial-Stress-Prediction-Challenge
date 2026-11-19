import pandas as pd
import numpy as np

f1 = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_champion_calibrated_master.csv'
f2 = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_fullrefit_synergy_master.csv'
f3 = '/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_pure_logit_slope_sharpened.csv'

df1 = pd.read_csv(f1)['Target'].values
df2 = pd.read_csv(f2)['Target'].values
df3 = pd.read_csv(f3)['Target'].values

print("f1 (submitted PB): mean:", df1.mean(), "min:", df1.min(), "max:", df1.max())
print("f2 (fullrefit synergy): mean:", df2.mean(), "min:", df2.min(), "max:", df2.max())
print("f3 (pure slope): mean:", df3.mean(), "min:", df3.min(), "max:", df3.max())
print("corr f1 vs f2:", np.corrcoef(df1, df2)[0, 1])
print("corr f1 vs f3:", np.corrcoef(df1, df3)[0, 1])
