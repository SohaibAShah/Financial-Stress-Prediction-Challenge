import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_v33 = np.load(ROOT / 'oof_v33_cb_shocks.npy')

print("Raw oof_v33 mean:", oof_v33.mean())
print("Raw oof_v33 LogLoss:", log_loss(y_true, np.clip(oof_v33, 1e-6, 1.0 - 1e-6)))
print("Raw oof_v33 AUC:", roc_auc_score(y_true, oof_v33))

def match_prior(p, target_mean=0.1500):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# Check slope sharpening on oof_v33 alone
z_v33 = logit(np.clip(oof_v33, 1e-6, 1.0 - 1e-6))
for slope in [0.95, 1.0, 1.02, 1.04, 1.05058, 1.08, 1.10]:
    p_s = match_prior(expit(slope * z_v33), 0.1500)
    ll = log_loss(y_true, p_s)
    auc = roc_auc_score(y_true, p_s)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"Slope {slope:.5f} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Score: {sc:.5f}")
