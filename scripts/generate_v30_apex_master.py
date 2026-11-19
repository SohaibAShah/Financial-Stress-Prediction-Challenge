import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test['ID'].values

# Load base models
p_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v26_champion_calibrated_master.csv')['Target'].values
p_pure = pd.read_csv(ROOT / 'submissions/sub_apex_v26_pure_logit_slope_sharpened.csv')['Target'].values
p_champ = pd.read_csv(ROOT / 'submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values

t25_d5 = np.load(ROOT / 'oof_v25/test_cb_d5.npy')
t25_d6 = np.load(ROOT / 'oof_v25/test_cb_d6.npy')
p_refit = 0.5 * t25_d5 + 0.5 * t25_d6

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# Purity masks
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

print(f"Mask counts: High = {mask_high.sum()}, Safe = {mask_safe.sum()}")

# Candidate 1: Golden Midpoint Synergy (50% XRGMMqBM + 50% rPr6XfS5)
# This perfectly averages the mild tail nudge with pure rank monotonicity
z_pb = logit(np.clip(p_pb, 1e-6, 1.0 - 1e-6))
z_pure = logit(np.clip(p_pure, 1e-6, 1.0 - 1e-6))
p_sub_golden = match_prior(expit(0.50 * z_pb + 0.50 * z_pure), 0.15235)

# Candidate 2: Apex Refit Trinity Master (80% Champ + 20% 10-Seed Refit) + Slope 1.05058 + Gentle Tail Nudge (weight 0.25)
z_champ = logit(np.clip(p_champ, 1e-6, 1.0 - 1e-6))
z_ref = logit(np.clip(p_refit, 1e-6, 1.0 - 1e-6))
z_trinity = 0.82 * z_champ + 0.18 * z_ref
p_trinity_sharp = match_prior(expit(1.05058 * z_trinity), 0.15235)

p_sub_trinity = p_trinity_sharp.copy()
p_sub_trinity[mask_high] = 0.75 * p_sub_trinity[mask_high] + 0.25 * 0.995
p_sub_trinity[mask_safe] = 0.75 * p_sub_trinity[mask_safe] + 0.25 * 0.015
p_sub_trinity = match_prior(p_sub_trinity, 0.15235)

# Candidate 3: Pure Refit Scaled (85% Champ + 15% 10-Seed Refit) + Monotonic Slope 1.05058 (Zero Tail Nudges)
p_sub_pure_refit = match_prior(expit(1.05058 * (0.85 * z_champ + 0.15 * z_ref)), 0.15235)

candidates = [
    ("sub_apex_v30_golden_synergy_pb_pure.csv", p_sub_golden, "Golden Midpoint: 50% PB (XRGMMqBM) + 50% Pure (rPr6XfS5)"),
    ("sub_apex_v30_trinity_refit_calibrated_master.csv", p_sub_trinity, "Trinity Refit: 82% Champ + 18% 10-Seed Refit + Slope 1.0506 + Gentle Tails"),
    ("sub_apex_v30_pure_refit_monotonic_sharp.csv", p_sub_pure_refit, "Pure Monotonic Refit: 85% Champ + 15% 10-Seed Refit (Zero Overrides)"),
]

print("\n" + "=" * 80)
print(f"{'File Name':48s} | {'Mean':7s} | {'Min':7s} | {'Max':7s} | {'Corr vs PB':11s}")
print("-" * 80)

for filename, p, desc in candidates:
    assert len(p) == 30000
    assert not np.isnan(p).any()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert abs(p.mean() - 0.15235) < 1e-5
    
    sub = pd.DataFrame({'ID': test_ids, 'Target': p})
    sub_path = ROOT / 'submissions' / filename
    sub.to_csv(sub_path, index=False)
    sub.to_csv(desktop_dir / filename, index=False)
    
    corr = np.corrcoef(p, p_pb)[0, 1]
    print(f"{filename:48s} | {p.mean():.5f} | {p.min():.5f} | {p.max():.5f} | {corr:11.6f}")

print("=" * 80)
print("All V30 submissions generated, verified, and copied to Desktop!")
