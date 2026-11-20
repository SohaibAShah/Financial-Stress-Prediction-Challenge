import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar

train = pd.read_csv('data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

oof_nn = np.load('oof_v18_grand_neural_meta.npy')
oof_cb = np.load('oof_v19_cb_multicat_3seed.npy')
oof_te = np.load('oof_v24_te_catboost.npy')

blend = 0.57 * oof_nn + 0.24 * oof_cb + 0.19 * oof_te

def comp_score(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    ll = log_loss(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    return 0.6 * (1.0 - ll / 0.595) + 0.4 * auc, ll, auc

def match_prior(p, target_mean=0.150):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    def fn(b):
        return expit(z - b).mean() - target_mean
    res = root_scalar(fn, bracket=[-1.0, 1.0])
    return expit(z - res.root)

p_base = match_prior(blend, 0.150)
s_base, ll_base, auc_base = comp_score(y, p_base)
print(f"Base Non-Negative Blend: Score={s_base:.5f} | LogLoss={ll_base:.5f} | AUC={auc_base:.5f}")

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: train[c].fillna(0).values.astype(float)

in_rec3 = (sum(f(f"m1_{c}_total_value") for c in in_ch) + 
           sum(f(f"m2_{c}_total_value") for c in in_ch) + 
           sum(f(f"m3_{c}_total_value") for c in in_ch)) / 3.0
out_rec3 = (sum(f(f"m1_{c}_total_value") for c in out_ch) + 
            sum(f(f"m2_{c}_total_value") for c in out_ch) + 
            sum(f(f"m3_{c}_total_value") for c in out_ch)) / 3.0

burn_rec3 = (out_rec3 + 1.0) / (in_rec3 + 1.0)
bal_m1 = f("m1_daily_avg_bal")

# Test purity updates
for burn_thresh in [8.0, 10.0, 12.0, 15.0]:
    for bal_thresh in [1000, 2000]:
        mask_high = (burn_rec3 > burn_thresh) & (bal_m1 < bal_thresh)
        mask_safe = (burn_rec3 < 0.20) & (bal_m1 > 10000)
        
        for w_high in [0.98, 0.99, 0.995]:
            p_mod = p_base.copy()
            p_mod[mask_high] = np.maximum(p_mod[mask_high], w_high)
            p_mod[mask_safe] = np.minimum(p_mod[mask_safe], 0.02)
            p_mod = match_prior(p_mod, 0.150)
            
            s, ll, a = comp_score(y, p_mod)
            gain = s - s_base
            if gain > 0.0001:
                print(f"Burn>{burn_thresh:4.1f}, Bal<{bal_thresh:4d}, Target={w_high}: Score={s:.5f} (+{gain*1e5:4.0f} pts) | LL={ll:.5f} | AUC={a:.5f}")
