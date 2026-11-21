import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

subs = {
    'dYcdh (v46 Trinity #1 PB: 0.7403333)': ROOT / 'submissions/sub_apex_v46_pure_champion_trinity.csv',
    'GMoc3 (v41 Golden  #2 PB: 0.7403331)': ROOT / 'submissions/sub_apex_v41_golden_synergy_sp3_akt.csv',
    'vEdU  (v44 Dual    #3 PB: 0.7403330)': ROOT / 'submissions/sub_apex_v44_dual_record_gmoc3_sp3.csv',
    'SP3   (v38 Synergy #4 PB: 0.7403327)': ROOT / 'submissions/sub_apex_v38_synergy_w90_9.csv',
    'cA4E  (v44 TriPeak #5 PB: 0.7403327)': ROOT / 'submissions/sub_apex_v44_tri_peak_golden_mean.csv',
    'Apje  (v43 AUC Max #6 PB: 0.7403321)': ROOT / 'submissions/sub_apex_v43_auc_maximizer_w8020.csv',
    'Akt   (v39 Master  #7 PB: 0.7403315)': ROOT / 'submissions/sub_apex_v39_master_synergy_w85_15.csv',
    '7qu   (v38 LogLoss #8 PB: 0.7403301)': ROOT / 'submissions/sub_apex_v38_synergy_w85_15.csv',
}

dfs = {}
for name, p in subs.items():
    dfs[name] = pd.read_csv(p)['Target'].values

df_corr = pd.DataFrame(index=subs.keys(), columns=subs.keys(), dtype=float)
for k1 in subs:
    for k2 in subs:
        df_corr.loc[k1, k2] = np.corrcoef(dfs[k1], dfs[k2])[0, 1]

print("=== CORRELATION MATRIX OF OUR TOP VERIFIED LEADERBOARD SUBMISSIONS ===")
print(df_corr.to_string())

print("\n=== SUMMARY METRICS ===")
for k in subs:
    p = dfs[k]
    print(f"{k:40s} | Mean: {p.mean():.6f} | Std: {p.std():.5f} | Min: {p.min():.6f} | Max: {p.max():.6f}")
