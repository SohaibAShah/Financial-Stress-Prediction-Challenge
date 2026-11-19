import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

# Load OOFs
oof_neural = np.load(ROOT / 'oof_v18_grand_neural_meta.npy')
oof_v19 = np.load(ROOT / 'oof_v19_cb_multicat_3seed.npy')
oof_v24_cb = np.load(ROOT / 'oof_v24_te_catboost.npy')
oof_champ = 0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb

oof_v27_panel = np.load(ROOT / 'oof_v27_cust_panel_cb.npy')

def match_prior(p, target_mean=0.1500):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# Check individual OOF performance
print("=== Individual OOF Performance ===")
for name, arr in [("Champion Base", oof_champ), ("V27 Customer Panel CB", oof_v27_panel)]:
    p = match_prior(arr, 0.1500)
    ll = log_loss(y_true, p)
    auc = roc_auc_score(y_true, p)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"{name:25s} | LogLoss: {ll:.5f} | AUC: {auc:.5f} | Score: {sc:.5f}")

# Check correlation between Champion and V27
corr = np.corrcoef(oof_champ, oof_v27_panel)[0, 1]
print(f"\nCorrelation between Champion and V27 Panel: {corr:.5f}")

# Check logit blend of Champion with V27 Panel
z_champ = logit(np.clip(oof_champ, 1e-6, 1.0 - 1e-6))
z_panel = logit(np.clip(oof_v27_panel, 1e-6, 1.0 - 1e-6))

ll_c = log_loss(y_true, match_prior(expit(1.05058 * z_champ), 0.1500))
auc_c = roc_auc_score(y_true, match_prior(expit(1.05058 * z_champ), 0.1500))
sc_c = 0.6 * (1.0 - ll_c / 0.595) + 0.4 * auc_c
print(f"\nChampion Sharpened Base OOF: LogLoss={ll_c:.5f}, AUC={auc_c:.5f}, Score={sc_c:.5f}")

print("\n=== Blending V27 Customer Panel at Various Weights ===")
for w in [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:
    z_b = (1.0 - w) * z_champ + w * z_panel
    p_b = match_prior(expit(1.05058 * z_b), 0.1500)
    ll = log_loss(y_true, p_b)
    auc = roc_auc_score(y_true, p_b)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"Weight V27 = {w:4.2f} -> LogLoss: {ll:.5f} ({ll-ll_c:+.5f}) | AUC: {auc:.5f} ({auc-auc_c:+.5f}) | Score: {sc:.5f} ({sc-sc_c:+.5f})")
