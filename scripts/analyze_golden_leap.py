import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

subs = {
    'GMoc3whH (PB 0.740333095)': ROOT / 'submissions/sub_apex_v41_golden_synergy_sp3_akt.csv',
    'SP3WhLbY (Score PB 0.740332678)': ROOT / 'submissions/sub_apex_v38_synergy_w90_9.csv',
    'AktNAiUW (AUC PB 0.922914258)': ROOT / 'submissions/sub_apex_v39_master_synergy_w85_15.csv',
    '7quVKE3Q (LogLoss PB 0.226919722)': ROOT / 'submissions/sub_apex_v38_synergy_w85_15.csv',
    'XtV4VAP8 (35-Model Backbone AUC 0.922921)': ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv',
}

df_preds = {}
for name, pth in subs.items():
    if pth.exists():
        df_preds[name] = pd.read_csv(pth)['Target'].values

print("Loaded verified test predictions:")
for k, v in df_preds.items():
    print(f"{k[:42]:42s} | Mean: {v.mean():.6f} | Min: {v.min():.6f} | Max: {v.max():.6f} | Std: {v.std():.6f}")

print("\nCorrelations:")
keys = list(df_preds.keys())
for i in range(len(keys)):
    for j in range(i+1, len(keys)):
        corr = np.corrcoef(df_preds[keys[i]], df_preds[keys[j]])[0, 1]
        print(f"{keys[i][:25]:25s} vs {keys[j][:25]:25s} : {corr:.7f}")
