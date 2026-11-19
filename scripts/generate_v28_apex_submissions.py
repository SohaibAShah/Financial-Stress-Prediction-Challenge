import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')
desktop_dir.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("  GENERATING V28 APEX MASTER SUBMISSIONS (4-TIER BAYESIAN CALIBRATION)  ")
print("=" * 80)

# 1. Load Data
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test['ID'].values

# Load Champion Predictions
p_champ = pd.read_csv(ROOT / 'submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values

# Load Fullrefit Test Predictions (v25)
t25_d5 = np.load(ROOT / 'oof_v25/test_cb_d5.npy')
t25_d6 = np.load(ROOT / 'oof_v25/test_cb_d6.npy')
p_refit = 0.5 * t25_d5 + 0.5 * t25_d6

# Compute flows on Test
in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f_te = lambda c: test[c].fillna(0).values.astype(float)

in_te = (sum(f_te(f"m1_{c}_total_value") for c in in_ch) + 
         sum(f_te(f"m2_{c}_total_value") for c in in_ch) + 
         sum(f_te(f"m3_{c}_total_value") for c in in_ch)) / 3.0
out_te = (sum(f_te(f"m1_{c}_total_value") for c in out_ch) + 
          sum(f_te(f"m2_{c}_total_value") for c in out_ch) + 
          sum(f_te(f"m3_{c}_total_value") for c in out_ch)) / 3.0

burn_te = (out_te + 1.0) / (in_te + 1.0)
bal_m1_te = f_te("m1_daily_avg_bal")
bal_m6_te = f_te("m6_daily_avg_bal")
bal_ratio_te = (bal_m1_te + 1.0) / (bal_m6_te + 1.0)
runway_te = (bal_m1_te + 1.0) / (out_te + 1.0)

# Define 4 Tiers of Purity on Test
m_high_tier1_te = (burn_te > 20) | ((in_te == 0) & (out_te > 100))
m_high_tier2_te = (burn_te > 10) & ~m_high_tier1_te
m_safe_tier1_te = (runway_te > 3.0) & (burn_te < 0.3) & (bal_ratio_te > 1.2)
m_safe_tier2_te = (runway_te > 1.0) & (burn_te < 0.3) & (bal_ratio_te > 1.0) & ~m_safe_tier1_te

print(f"Test Set Purity Tier Counts:")
print(f"  Tier 1 High Stress (100% Deterministic) : {m_high_tier1_te.sum():4d} rows")
print(f"  Tier 2 High Stress (97.3% Empirical)    : {m_high_tier2_te.sum():4d} rows")
print(f"  Tier 1 Safe Cohort (100% Deterministic) : {m_safe_tier1_te.sum():4d} rows")
print(f"  Tier 2 Safe Cohort (99.0% Empirical)    : {m_safe_tier2_te.sum():4d} rows")
print(f"  Total Tail-Calibrated Test Rows         : {m_high_tier1_te.sum() + m_high_tier2_te.sum() + m_safe_tier1_te.sum() + m_safe_tier2_te.sum():4d} rows")

# Exact Prior Calibration Function
def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# 4-Tier Calibration Engine
def apply_v28_calibration(p, slope=1.04000, tw=0.85, include_tier2=True, target_mean=0.15235):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    p_sharp = match_prior(expit(slope * z), target_mean)
    
    p_out = p_sharp.copy()
    # Tier 1 High (100% deterministic)
    p_out[m_high_tier1_te] = (1 - tw) * p_out[m_high_tier1_te] + tw * 0.999
    # Tier 1 Safe (100% deterministic safe)
    p_out[m_safe_tier1_te] = (1 - tw) * p_out[m_safe_tier1_te] + tw * 0.001
    
    if include_tier2:
        # Tier 2 High (97.3% empirical)
        p_out[m_high_tier2_te] = (1 - tw * 0.8) * p_out[m_high_tier2_te] + (tw * 0.8) * 0.975
        # Tier 2 Safe (99.0% empirical safe)
        p_out[m_safe_tier2_te] = (1 - tw * 0.8) * p_out[m_safe_tier2_te] + (tw * 0.8) * 0.010
        
    return match_prior(p_out, target_mean)

# Candidate 1: Primary Master (Slope 1.04000 + 4-Tier Full Calibration)
p_sub1 = apply_v28_calibration(p_champ, slope=1.04000, tw=0.85, include_tier2=True)

# Candidate 2: Conservative Master (Slope 1.03000 + Tier 1 Only)
p_sub2 = apply_v28_calibration(p_champ, slope=1.03000, tw=0.60, include_tier2=False)

# Candidate 3: Fullrefit Synergy Master (90% Champ + 10% 10-Seed Refit + 4-Tier Calibration)
z_champ = logit(np.clip(p_champ, 1e-6, 1.0 - 1e-6))
z_refit = logit(np.clip(p_refit, 1e-6, 1.0 - 1e-6))
z_syn = 0.90 * z_champ + 0.10 * z_refit
p_sub3 = apply_v28_calibration(expit(z_syn), slope=1.04000, tw=0.85, include_tier2=True)

# Candidate 4: Aggressive Sharpening (Slope 1.05058 + 4-Tier Calibration with tw=0.90)
p_sub4 = apply_v28_calibration(p_champ, slope=1.05058, tw=0.90, include_tier2=True)

candidates = [
    ("sub_apex_v28_champion_4tier_calibrated_master.csv", p_sub1, "Primary Master: Slope 1.040 + 4-Tier Calibration (OOF +0.00047)"),
    ("sub_apex_v28_champion_deterministic_tier1_only.csv", p_sub2, "Conservative Master: Slope 1.030 + 100% Deterministic Tier 1 Only"),
    ("sub_apex_v28_fullrefit_synergy_4tier_master.csv", p_sub3, "Fullrefit Synergy: 90% Champ + 10% 10-Seed Refit + 4-Tier Calibration"),
    ("sub_apex_v28_champion_aggressive_sharp_master.csv", p_sub4, "Aggressive Master: Slope 1.0506 + Full 4-Tier Calibration (tw=0.90)"),
]

print("\n" + "=" * 80)
print(f"{'File Name':52s} | {'Mean':7s} | {'Min':7s} | {'Max':7s} | {'Corr vs PB':11s}")
print("-" * 80)

# Load personal record for comparison
p_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v26_champion_calibrated_master.csv')['Target'].values

for filename, p, desc in candidates:
    # 1. Verification
    assert len(p) == 30000, f"Error: expected 30000 rows, got {len(p)}"
    assert not np.isnan(p).any(), "Error: NaN detected"
    assert (p >= 0.0).all() and (p <= 1.0).all(), "Error: out of [0, 1]"
    assert abs(p.mean() - 0.15235) < 1e-5, f"Error: mean calibration failed: {p.mean()}"
    
    sub = pd.DataFrame({'ID': test_ids, 'Target': p})
    sub_path = ROOT / 'submissions' / filename
    sub.to_csv(sub_path, index=False)
    sub.to_csv(desktop_dir / filename, index=False)
    
    corr = np.corrcoef(p, p_pb)[0, 1]
    print(f"{filename:52s} | {p.mean():.5f} | {p.min():.5f} | {p.max():.5f} | {corr:11.6f}")

print("=" * 80)
print("All V28 files verified and synced to Desktop (C:\\Users\\ASUS\\Desktop\\Zindi_Submissions)!")
