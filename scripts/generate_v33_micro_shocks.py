import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test['ID'].values

# Load All-Time PB (XtV4VAP8)
p_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values

# Load test shock predictions
test_cb_shocks = np.load(ROOT / 'test_v33_cb_shocks.npy')

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

z_pb = logit(np.clip(p_pb, 1e-6, 1.0 - 1e-6))
z_shocks = logit(np.clip(test_cb_shocks, 1e-6, 1.0 - 1e-6))

# 95% PB + 5% Shocks (Ultra-gentle infusion)
z_syn_9505 = 0.95 * z_pb + 0.05 * z_shocks
p_syn_9505 = match_prior(expit(z_syn_9505), 0.15235)

filename = "sub_apex_v33_shock_synergy_9505.csv"
sub = pd.DataFrame({'ID': test_ids, 'Target': p_syn_9505})
sub.to_csv(ROOT / 'submissions' / filename, index=False)
sub.to_csv(desktop_dir / filename, index=False)

print(f"Generated {filename}: mean={p_syn_9505.mean():.5f}, min={p_syn_9505.min():.6f}, max={p_syn_9505.max():.6f}, corr vs PB={np.corrcoef(p_syn_9505, p_pb)[0, 1]:.6f}")
