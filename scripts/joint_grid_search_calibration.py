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

# Joint grid search over slope and tail_w:
best_sc = sc_base
best_params = None

for slope in [1.02, 1.04, 1.05058, 1.06, 1.08, 1.10]:
    for tail_w in [0.3, 0.5, 0.7, 0.8, 0.9]:
        # 1. Slope scaling
        z = logit(np.clip(oof_champ, 1e-6, 1.0 - 1e-6))
        p_sharp = match_prior(expit(slope * z), 0.1500)
        
        # 2. Tail adjustments
        p_adj = p_sharp.copy()
        
        # Burn > 20 (100% true)
        m20 = (burn_rec3 > 20)
        p_adj[m20] = (1 - tail_w) * p_adj[m20] + tail_w * 0.999
        
        # Burn 10..20 (97.3% true)
        m10 = (burn_rec3 > 10) & (burn_rec3 <= 20)
        p_adj[m10] = (1 - tail_w) * p_adj[m10] + tail_w * 0.975
        
        # Super safe
        msafe = (burn_rec3 < 0.5) & (bal_ratio > 1.0)
        p_adj[msafe] = (1 - tail_w * 0.5) * p_adj[msafe] + (tail_w * 0.5) * (p_adj[msafe] * (0.0325 / 0.0375))
        
        # 3. Match prior
        p_final = match_prior(p_adj, 0.1500)
        
        ll = log_loss(y_true, p_final)
        auc = roc_auc_score(y_true, p_final)
        sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
        
        if sc > best_sc:
            best_sc = sc
            best_params = (slope, tail_w, ll, auc)
            print(f"NEW BEST -> Slope: {slope:.5f}, Tail_w: {tail_w:.2f} | LL: {ll:.5f} ({ll-ll_base:+.5f}) | AUC: {auc:.5f} | Score: {sc:.5f} ({sc-sc_base:+.5f})")

print(f"\nFinal Optimal Parameters: Slope={best_params[0]}, Tail_w={best_params[1]}")
print(f"Optimal OOF Score: {best_sc:.5f} (Gain: +{best_sc - sc_base:.5f})")
