import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')
sub_v22 = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values

y_train = train['liquidity_stress_next_30d'].values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")

def compute_metrics(df):
    f = lambda c: df[c].fillna(0).values.astype(float)
    
    in_rec3 = (sum(f(f"m1_{c}_total_value") for c in in_ch) + 
               sum(f(f"m2_{c}_total_value") for c in in_ch) + 
               sum(f(f"m3_{c}_total_value") for c in in_ch)) / 3.0
               
    out_rec3 = (sum(f(f"m1_{c}_total_value") for c in out_ch) + 
                sum(f(f"m2_{c}_total_value") for c in out_ch) + 
                sum(f(f"m3_{c}_total_value") for c in out_ch)) / 3.0
                
    in_old3 = (sum(f(f"m4_{c}_total_value") for c in in_ch) + 
               sum(f(f"m5_{c}_total_value") for c in in_ch) + 
               sum(f(f"m6_{c}_total_value") for c in in_ch)) / 3.0
               
    burn_rec3 = (out_rec3 + 1.0) / (in_rec3 + 1.0)
    in_ratio_rec3_old3 = (in_rec3 + 1.0) / (in_old3 + 1.0)
    
    in_m1 = sum(f(f"m1_{c}_total_value") for c in in_ch)
    in_m2 = sum(f(f"m2_{c}_total_value") for c in in_ch)
    in_m3 = sum(f(f"m3_{c}_total_value") for c in in_ch)
    zero_inflow_3m = (in_m1 == 0) & (in_m2 == 0) & (in_m3 == 0)
    
    bal_m1 = f("m1_daily_avg_bal")
    bal_m6 = f("m6_daily_avg_bal")
    bal_ratio = (bal_m1 + 1.0) / (bal_m6 + 1.0)
    
    return {
        'burn_rec3': burn_rec3,
        'in_ratio_rec3_old3': in_ratio_rec3_old3,
        'zero_inflow_3m': zero_inflow_3m,
        'bal_ratio': bal_ratio,
        'out_rec3': out_rec3,
        'in_rec3': in_rec3,
        'bal_m1': bal_m1,
    }

m_tr = compute_metrics(train)
m_te = compute_metrics(test)

rules = [
    ("burn_rec3 > 20.0", m_tr['burn_rec3'] > 20.0, m_te['burn_rec3'] > 20.0),
    ("burn_rec3 > 14.46", m_tr['burn_rec3'] > 14.46, m_te['burn_rec3'] > 14.46),
    ("burn_rec3 > 10.0", m_tr['burn_rec3'] > 10.0, m_te['burn_rec3'] > 10.0),
    ("zero_inflow_3m == True", m_tr['zero_inflow_3m'], m_te['zero_inflow_3m']),
    ("in_ratio_rec3_old3 <= 0.0246", m_tr['in_ratio_rec3_old3'] <= 0.0246, m_te['in_ratio_rec3_old3'] <= 0.0246),
    ("burn_rec3 > 5.0", m_tr['burn_rec3'] > 5.0, m_te['burn_rec3'] > 5.0),
    ("burn_rec3 < 0.3 AND bal_ratio > 1.0", (m_tr['burn_rec3'] < 0.3) & (m_tr['bal_ratio'] > 1.0), (m_te['burn_rec3'] < 0.3) & (m_te['bal_ratio'] > 1.0)),
]

print("=== CHECKING MODEL PREDICTIONS ON HIGH-PURITY SUBSETS ===")
print(f"{'Rule':38s} | {'Train N':7s} | {'Train Rate':10s} | {'Test N':6s} | {'Test Model Mean':15s} | {'Test Model Min/Max':18s}")
print("-" * 105)
for name, tr_mask, te_mask in rules:
    tr_n = tr_mask.sum()
    tr_rate = y_train[tr_mask].mean()
    te_n = te_mask.sum()
    te_preds = sub_v22[te_mask]
    print(f"{name:38s} | {tr_n:7d} | {tr_rate*100:9.2f}% | {te_n:6d} | {te_preds.mean():15.4f} | {te_preds.min():.4f} / {te_preds.max():.4f}")
