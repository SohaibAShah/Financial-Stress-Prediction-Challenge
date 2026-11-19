"""
Generate standalone submission for v25 fullrefit (5 seeds depth 5 + 5 seeds depth 6 on all 40,000 rows)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test_df = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test_df['ID'].values

t5 = np.load(ROOT / 'oof_v25/test_cb_d5.npy')
t6 = np.load(ROOT / 'oof_v25/test_cb_d6.npy')

# 50/50 logit blend of d5 and d6 fullrefits
CLIP = 1e-6
z = 0.5 * logit(np.clip(t5, CLIP, 1 - CLIP)) + 0.5 * logit(np.clip(t6, CLIP, 1 - CLIP))

def match_prior(z, target_mean=0.15000):
    def f(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(f, bracket=[-0.3, 0.3])
    return expit(z - res.root)

p_v25_0150 = match_prior(z, 0.15000)
p_v25_raw = expit(z)

# Option A: calibrated to 0.1500
sub_a = pd.DataFrame({'ID': test_ids, 'Target': p_v25_0150})
sub_a.to_csv(ROOT / 'submissions/sub_champion_v25_fullrefit_prior150.csv', index=False)
sub_a.to_csv(desktop_dir / 'sub_champion_v25_fullrefit_prior150.csv', index=False)

# Option B: raw refit mean
sub_b = pd.DataFrame({'ID': test_ids, 'Target': p_v25_raw})
sub_b.to_csv(ROOT / 'submissions/sub_champion_v25_fullrefit_raw.csv', index=False)
sub_b.to_csv(desktop_dir / 'sub_champion_v25_fullrefit_raw.csv', index=False)

print(f"Generated v25 fullrefit submissions:")
print(f"  Calibrated 0.1500: mean={p_v25_0150.mean():.6f}, min={p_v25_0150.min():.6f}, max={p_v25_0150.max():.6f}")
print(f"  Raw refit mean   : mean={p_v25_raw.mean():.6f}, min={p_v25_raw.min():.6f}, max={p_v25_raw.max():.6f}")
