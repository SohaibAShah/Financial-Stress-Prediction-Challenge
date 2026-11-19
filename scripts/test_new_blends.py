import pandas as pd
import numpy as np
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

# Load test predictions
p_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v26_champion_calibrated_master.csv')['Target'].values
p_pure = pd.read_csv(ROOT / 'submissions/sub_apex_v26_pure_logit_slope_sharpened.csv')['Target'].values
p_champ = pd.read_csv(ROOT / 'submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values

t25_d5 = np.load(ROOT / 'oof_v25/test_cb_d5.npy')
t25_d6 = np.load(ROOT / 'oof_v25/test_cb_d6.npy')
p_refit = 0.5 * t25_d5 + 0.5 * t25_d6

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# Blend 1: 50% PB + 50% Pure
z_pb = logit(np.clip(p_pb, 1e-6, 1.0 - 1e-6))
z_pure = logit(np.clip(p_pure, 1e-6, 1.0 - 1e-6))
z_blend_5050 = 0.5 * z_pb + 0.5 * z_pure
p_blend_5050 = match_prior(expit(z_blend_5050), 0.15235)

# Blend 2: 80% Champion + 20% Full Data Refit with Slope 1.05058
z_champ = logit(np.clip(p_champ, 1e-6, 1.0 - 1e-6))
z_ref = logit(np.clip(p_refit, 1e-6, 1.0 - 1e-6))
z_ref_syn = 0.85 * z_champ + 0.15 * z_ref
p_ref_syn = match_prior(expit(1.05058 * z_ref_syn), 0.15235)

print("Correlation between PB and 50/50 blend    :", np.corrcoef(p_pb, p_blend_5050)[0, 1])
print("Correlation between PB and Refit Synergy :", np.corrcoef(p_pb, p_ref_syn)[0, 1])
print("Mean of PB            :", p_pb.mean())
print("Mean of 50/50 blend   :", p_blend_5050.mean())
print("Mean of Refit Synergy :", p_ref_syn.mean())
