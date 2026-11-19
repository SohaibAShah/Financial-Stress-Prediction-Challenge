import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_neural = np.load(ROOT / 'oof_v18_grand_neural_meta.npy')
oof_v19 = np.load(ROOT / 'oof_v19_cb_multicat_3seed.npy')
oof_v24_cb = np.load(ROOT / 'oof_v24_te_catboost.npy')

def match_prior(p, target_mean=0.1500):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# Old champion (35% Neural, 35% V19, 30% V24)
z_champ = logit(np.clip(0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb, 1e-6, 1.0 - 1e-6))
p_champ = match_prior(expit(1.05058 * z_champ), 0.1500)

# Neural dominant (59% Neural, 31.5% V19, 9.5% V24)
z_nd = logit(np.clip(0.59 * oof_neural + 0.315 * oof_v19 + 0.095 * oof_v24_cb, 1e-6, 1.0 - 1e-6))
p_nd = match_prior(expit(1.05058 * z_nd), 0.1500)

ll_c, auc_c = log_loss(y_true, p_champ), roc_auc_score(y_true, p_champ)
ll_nd, auc_nd = log_loss(y_true, p_nd), roc_auc_score(y_true, p_nd)

sc_c = 0.6 * (1.0 - ll_c / 0.595) + 0.4 * auc_c
sc_nd = 0.6 * (1.0 - ll_nd / 0.595) + 0.4 * auc_nd

print(f"Old Champion OOF    : LL={ll_c:.5f}, AUC={auc_c:.5f}, Score={sc_c:.5f}")
print(f"Neural-Dominant OOF : LL={ll_nd:.5f}, AUC={auc_nd:.5f}, Score={sc_nd:.5f} (Score diff: {sc_nd - sc_c:+.5f})")

# Test blending them:
for w in [0.2, 0.4, 0.5, 0.6, 0.8]:
    z_b = (1 - w) * z_champ + w * z_nd
    p_b = match_prior(expit(1.05058 * z_b), 0.1500)
    ll = log_loss(y_true, p_b)
    auc = roc_auc_score(y_true, p_b)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"Weight Neural-Dominant {w:.1f} -> LL={ll:.5f}, AUC={auc:.5f}, Score={sc:.5f}")
