import pandas as pd
import numpy as np
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = '/home/syed/PhD/Zindigi_Financial_Stress'

train = pd.read_csv(f'{ROOT}/data/raw/Train.csv')
test = pd.read_csv(f'{ROOT}/data/raw/Test.csv')
sub_v22 = pd.read_csv(f'{ROOT}/submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values

p_orig = sub_v22.copy()
print(f"Original Champion v22: mean = {p_orig.mean():.6f}, min = {p_orig.min():.6f}, max = {p_orig.max():.6f}")

# 1. Slope Sharpening
SLOPE = 1.05058
z = logit(np.clip(p_orig, 1e-6, 1.0 - 1e-6))
z_sharp = SLOPE * z

# Re-align mean to 0.15235
def match_prior(z_vals, target_mean=0.15235):
    def f(delta):
        return expit(z_vals - delta).mean() - target_mean
    res = root_scalar(f, bracket=[-0.5, 0.5])
    return expit(z_vals - res.root)

p_sharp = match_prior(z_sharp, 0.15235)
print(f"After Slope Sharpening (slope={SLOPE}): mean = {p_sharp.mean():.6f}, min = {p_sharp.min():.6f}, max = {p_sharp.max():.6f}")

# 2. Extract Test Features for Purity Adjustments
in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: test[c].fillna(0).values.astype(float)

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

mask_high = (burn_rec3 > 15.0) | (zero_inflow_3m & (out_rec3 > 100)) | (in_ratio_rec3_old3 < 0.02)
mask_safe = (burn_rec3 < 0.2) & (bal_ratio > 1.5) & (bal_m1 > 10000)

print(f"\nExtreme cohorts on Test (30,000 rows):")
print(f"  High stress cohort: {mask_high.sum()} rows ({mask_high.mean()*100:.2f}%)")
print(f"  Safe cohort       : {mask_safe.sum()} rows ({mask_safe.mean()*100:.2f}%)")

p_apex = p_sharp.copy()
# Bayesian soft-nudge
p_apex[mask_high] = 0.5 * p_apex[mask_high] + 0.5 * 0.995
p_apex[mask_safe] = 0.5 * p_apex[mask_safe] + 0.5 * 0.015

# Re-calibrate prior to exact 0.15235
z_apex = logit(np.clip(p_apex, 1e-6, 1.0 - 1e-6))
p_final = match_prior(z_apex, 0.15235)

print(f"\nFinal Calibrated Apex Predictions:")
print(f"  Mean: {p_final.mean():.6f}")
print(f"  Min : {p_final.min():.6f}")
print(f"  Max : {p_final.max():.6f}")
print(f"  Correlation with original v22: {np.corrcoef(p_final, p_orig)[0, 1]:.6f}")
print(f"  Mean absolute change: {np.abs(p_final - p_orig).mean():.6f}")
print(f"  Max absolute change : {np.abs(p_final - p_orig).max():.6f}")
