import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress') if 'Path' in dir() else None
import pathlib
ROOT = pathlib.Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_neural = np.load(ROOT / 'oof_v18_grand_neural_meta.npy')
oof_v19 = np.load(ROOT / 'oof_v19_cb_multicat_3seed.npy')
oof_v24_cb = np.load(ROOT / 'oof_v24_te_catboost.npy')

oof_champ = 0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb

def match_prior(p, target_mean=0.1500):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# Base Champion
ll_c = log_loss(y_true, oof_champ)
auc_c = roc_auc_score(y_true, oof_champ)
sc_c = 0.6 * (1.0 - ll_c / 0.595) + 0.4 * auc_c
print(f"Champion Base OOF: LogLoss={ll_c:.5f}, AUC={auc_c:.5f}, Score={sc_c:.5f}")

# Grid search over slope on champion
for slope in [1.02, 1.03, 1.04, 1.05058, 1.06, 1.07]:
    z = logit(np.clip(oof_champ, 1e-6, 1.0 - 1e-6))
    p_sharp = match_prior(expit(slope * z), 0.1500)
    ll = log_loss(y_true, p_sharp)
    auc = roc_auc_score(y_true, p_sharp)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"Slope={slope:.5f} -> LogLoss: {ll:.5f} ({ll-ll_c:+.5f}) | AUC: {auc:.5f} | Score: {sc:.5f} ({sc-sc_c:+.5f})")
