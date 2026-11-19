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

def match_prior(probs, target_mean=0.1500):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

ll_base = log_loss(y_true, oof_champ)
auc_base = roc_auc_score(y_true, oof_champ)
sc_base = 0.6 * (1.0 - ll_base / 0.595) + 0.4 * auc_base
print(f"Base Champion OOF: LogLoss={ll_base:.5f}, AUC={auc_base:.5f}, Score={sc_base:.5f}")

# Experiment with calibrating the tail cohorts:
for tail_w in [0.2, 0.4, 0.6, 0.8, 1.0]:
    p_adj = oof_champ.copy()
    
    # 1. Extreme burn > 20 (true rate 100%)
    m_burn20 = (burn_rec3 > 20)
    p_adj[m_burn20] = (1 - tail_w) * p_adj[m_burn20] + tail_w * 0.999
    
    # 2. Burn 10..20 (true rate 97.3%)
    m_burn10 = (burn_rec3 > 10) & (burn_rec3 <= 20)
    p_adj[m_burn10] = (1 - tail_w) * p_adj[m_burn10] + tail_w * 0.975
    
    # 3. Super safe: burn < 0.5 & bal_ratio > 1 (true rate 3.25%)
    m_safe = (burn_rec3 < 0.5) & (bal_ratio > 1.0)
    # adjust towards true rate
    p_adj[m_safe] = (1 - tail_w * 0.5) * p_adj[m_safe] + (tail_w * 0.5) * (p_adj[m_safe] * (0.0325 / 0.0375))
    
    # Prior match
    p_adj = match_prior(p_adj, target_mean=0.1500)
    
    ll_adj = log_loss(y_true, p_adj)
    auc_adj = roc_auc_score(y_true, p_adj)
    sc_adj = 0.6 * (1.0 - ll_adj / 0.595) + 0.4 * auc_adj
    print(f"Tail Weight {tail_w:4.1f} -> LogLoss: {ll_adj:.5f} (diff {ll_adj-ll_base:+.5f}) | AUC: {auc_adj:.5f} | Score: {sc_adj:.5f} (diff {sc_adj-sc_base:+.5f})")
