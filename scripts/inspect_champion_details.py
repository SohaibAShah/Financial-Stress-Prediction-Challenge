import pandas as pd
import numpy as np

sub = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v22_logit_trinity_master.csv')
p = sub['Target'].values

print('=== CHAMPION v22 (Score 0.740259649) DETAILS ===')
print('Length:', len(p))
print('Mean:  ', np.mean(p))
print('Std:   ', np.std(p))
print('Min:   ', np.min(p))
print('Max:   ', np.max(p))
print('Quantiles:')
for q in [0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]:
    print(f'  {q*100:5.1f}%: {np.quantile(p, q):.6f}')

print('Extreme counts:')
print('  p < 0.001:', (p < 0.001).sum())
print('  p < 0.01: ', (p < 0.01).sum())
print('  p < 0.05: ', (p < 0.05).sum())
print('  p > 0.50: ', (p > 0.50).sum())
print('  p > 0.80: ', (p > 0.80).sum())
print('  p > 0.90: ', (p > 0.90).sum())
print('  p > 0.95: ', (p > 0.95).sum())
print('  p > 0.99: ', (p > 0.99).sum())
