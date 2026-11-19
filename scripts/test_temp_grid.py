import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
y_true = train["liquidity_stress_next_30d"].values

def proxy(ll, auc):
    return 0.6 * (1.0 - ll / 0.595) + 0.4 * auc

oof_v10_cb = np.load(ROOT / "oof_v10/oof_cb_3seed.npy")
oof_v10_lgb = np.load(ROOT / "oof_v10/oof_lgb.npy")
oof_v9_cb = np.load(ROOT / "oof_v9/oof_cb_avg.npy")
oof_v7_cb = np.load(ROOT / "oof_v7/oof_cb_avg.npy")
oof_v5_cb = np.load(ROOT / "oof_v5/oof_cb.npy")

w_m = [0.0944, 0.0130, 0.3948, 0.4395, 0.0584]
oof_master = w_m[0]*oof_v5_cb + w_m[1]*oof_v7_cb + w_m[2]*oof_v9_cb + w_m[3]*oof_v10_cb + w_m[4]*oof_v10_lgb

print("Testing Temperature Scaling Grid on Master OOF:")
for T in [0.90, 0.92, 0.94, 0.95, 0.96, 0.98, 1.00, 1.02, 1.05]:
    p = expit(logit(np.clip(oof_master, 1e-6, 1-1e-6)) / T)
    ll = log_loss(y_true, p)
    auc = roc_auc_score(y_true, p)
    print(f"  T = {T:4.2f} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy: {proxy(ll, auc):.5f}")
