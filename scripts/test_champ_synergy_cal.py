import pandas as pd
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_neural = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v18_grand_neural_meta.npy')
oof_v19 = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v19_cb_multicat_3seed.npy')
oof_v24_cb = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v24_te_catboost.npy')
oof_champ = 0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb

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
bal_m6 = f("m6_daily_avg_bal")
bal_ratio = (bal_m1 + 1.0) / (bal_m6 + 1.0)
runway = (bal_m1 + 1.0) / (out_rec3 + 1.0)

m_high_tier1 = (burn_rec3 > 20) | ((in_rec3 == 0) & (out_rec3 > 100))
m_high_tier2 = (burn_rec3 > 10) & ~m_high_tier1
m_safe_tier1 = (runway > 3.0) & (burn_rec3 < 0.3) & (bal_ratio > 1.2)
m_safe_tier2 = (runway > 1.0) & (burn_rec3 < 0.3) & (bal_ratio > 1.0) & ~m_safe_tier1

def match_prior(probs, target_mean=0.1500):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

def apply_4tier(probs, slope=1.04000, tw=0.85, target_mean=0.1500):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    p = match_prior(expit(slope * z), target_mean)
    p[m_high_tier1] = (1 - tw) * p[m_high_tier1] + tw * 0.999
    p[m_high_tier2] = (1 - tw * 0.8) * p[m_high_tier2] + (tw * 0.8) * 0.975
    p[m_safe_tier1] = (1 - tw) * p[m_safe_tier1] + tw * 0.001
    p[m_safe_tier2] = (1 - tw * 0.8) * p[m_safe_tier2] + (tw * 0.8) * 0.010
    return match_prior(p, target_mean)

# Test pure champion vs adding v24
p_champ_cal = apply_4tier(oof_champ)
ll_c = log_loss(y_true, p_champ_cal)
auc_c = roc_auc_score(y_true, p_champ_cal)
sc_c = 0.6 * (1.0 - ll_c / 0.595) + 0.4 * auc_c
print(f"Calibrated Champion: LogLoss={ll_c:.5f}, AUC={auc_c:.5f}, Score={sc_c:.5f}")

# Try synergy with v24
for w_v24 in [0.05, 0.10, 0.15, 0.20]:
    z_syn = (1.0 - w_v24) * logit(oof_champ) + w_v24 * logit(oof_v24_cb)
    p_syn = apply_4tier(expit(z_syn))
    ll = log_loss(y_true, p_syn)
    auc = roc_auc_score(y_true, p_syn)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"Weight V24 = {w_v24:.2f} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Score: {sc:.5f} ({sc-sc_c:+.5f})")
