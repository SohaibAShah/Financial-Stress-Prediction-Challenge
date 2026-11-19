import pandas as pd
import numpy as np

test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')
sub_champ = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values
sub_xrg = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_apex_v26_champion_calibrated_master.csv')['Target'].values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: test[c].fillna(0).values.astype(float)

in_rec3 = (sum(f(f"m1_{c}_total_value") for c in in_ch) + 
           sum(f(f"m2_{c}_total_value") for c in in_ch) + 
           sum(f(f"m3_{c}_total_value") for c in in_ch)) / 3.0
out_rec3 = (sum(f(f"m1_{c}_total_value") for c in out_ch) + 
            sum(f(f"m2_{c}_total_value") for c in out_ch) + 
            sum(f(f"m3_{c}_total_value") for c in out_ch)) / 3.0

burn_rec3 = (out_rec3 + 1.0) / (in_rec3 + 1.0)

for b_th in [8.0, 10.0, 12.0, 15.0, 20.0]:
    mask = (burn_rec3 > b_th)
    n = mask.sum()
    p_champ = sub_champ[mask].mean()
    p_xrg = sub_xrg[mask].mean()
    print(f"Test burn_rec3 > {b_th:4.1f}: N = {n:4d} | sub_champ mean: {p_champ:.4f} | sub_xrg mean: {p_xrg:.4f}")
