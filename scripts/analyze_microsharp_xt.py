import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

# Load XtV4VAP8 (sub_apex_v31_asymmetric_apex_w6040.csv) -> Score: 0.740325099
p_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

z_pb = logit(np.clip(p_pb, 1e-6, 1.0 - 1e-6))

# Let's see what micro-slopes do:
for slope in [1.001, 1.002, 1.003, 1.004, 1.005]:
    p_s = match_prior(expit(slope * z_pb), 0.15235)
    diff = np.abs(p_s - p_pb)
    print(f"Slope {slope:.3f} -> Mean: {p_s.mean():.5f}, Max diff: {diff.max():.6f}, Mean diff: {diff.mean():.6f}, Corr: {np.corrcoef(p_s, p_pb)[0, 1]:.7f}")
