import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test['ID'].values

# Load the proven public leaderboard champions:
# 1. SP3WhLbY (v38_w90_9) -> Public Score PB: 0.740332678 | LogLoss: 0.226922472
p_sp3 = pd.read_csv(ROOT / 'submissions/sub_apex_v38_synergy_w90_9.csv')['Target'].values

# 2. 7quVKE3Q (v38_w85_15) -> Public LogLoss Record: 0.226919722
p_7qu = pd.read_csv(ROOT / 'submissions/sub_apex_v38_synergy_w85_15.csv')['Target'].values

# 3. AktNAiUW (v39_w85_15) -> Public Score: 0.740331497 | ROC-AUC: 0.922914258
p_akt = pd.read_csv(ROOT / 'submissions/sub_apex_v39_master_synergy_w85_15.csv')['Target'].values

# 4. rPr6XfS5 (v26_pure_sharp) -> All-Time Peak Public ROC-AUC: 0.922945436
p_auc = pd.read_csv(ROOT / 'submissions/sub_apex_v26_pure_logit_slope_sharpened.csv')['Target'].values

# 5. Pure V38 Grand Neural MetaMLP
p_v38 = np.load(ROOT / 'test_v38_grand_neural_meta.npy')

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

p_v38_cal = match_prior(p_v38, 0.15235)

z_sp3 = logit(np.clip(p_sp3, 1e-6, 1.0 - 1e-6))
z_7qu = logit(np.clip(p_7qu, 1e-6, 1.0 - 1e-6))
z_akt = logit(np.clip(p_akt, 1e-6, 1.0 - 1e-6))
z_auc = logit(np.clip(p_auc, 1e-6, 1.0 - 1e-6))
z_v38 = logit(np.clip(p_v38_cal, 1e-6, 1.0 - 1e-6))

# Strategy 1: The "Dual-Peak" Synthesis
# 7quVKE3Q holds the lowest LogLoss (0.2269197).
# rPr6XfS5 holds the highest ROC-AUC (0.9229454).
# A 90/10 blend in logit space between 7quVKE3Q and rPr6XfS5:
# - Anchors on the 0.226919 LogLoss
# - Injects the 10% slope-sharpened AUC component
z_dual_9010 = 0.90 * z_7qu + 0.10 * z_auc
p_dual_9010 = match_prior(expit(z_dual_9010), 0.15235)

# Strategy 2: 92/08 Blend (Micro-AUC boost on LogLoss record)
z_dual_9208 = 0.92 * z_7qu + 0.08 * z_auc
p_dual_9208 = match_prior(expit(z_dual_9208), 0.15235)

# Strategy 3: 88/12 Blend between SP3WhLbY (Score PB) and rPr6XfS5 (AUC PB)
# AktNAiUW was 85/15. If 85/15 was slightly too far, 90/10 or 88/12 is the exact sweet spot!
z_sp3_8812 = 0.88 * z_sp3 + 0.12 * z_auc
p_sp3_8812 = match_prior(expit(z_sp3_8812), 0.15235)

# Strategy 4: Micro-Temperature Calibration (s = 1.004 on SP3WhLbY)
# Expands logit spread slightly to sharpen high-probability predictions without tail clipping
p_sp3_s1004 = match_prior(expit(1.004 * z_sp3), 0.15235)

candidates = [
    ("sub_apex_v40_dual_peak_w9010.csv", p_dual_9010, "Dual-Peak: 90% LogLoss Record (7qu) + 10% AUC Record (rPr)"),
    ("sub_apex_v40_dual_peak_w9208.csv", p_dual_9208, "Dual-Peak: 92% LogLoss Record (7qu) + 8% AUC Record (rPr)"),
    ("sub_apex_v40_sweetspot_w8812.csv", p_sp3_8812, "Sweet Spot: 88% Score PB (SP3) + 12% AUC Record (rPr)"),
    ("sub_apex_v40_sp3_microsharp_s1004.csv", p_sp3_s1004, "Micro-Sharpened SP3WhLbY (Slope 1.004)"),
]

print("=" * 90)
print(f"{'Filename':40s} | {'Mean':7s} | {'Min':8s} | {'Max':8s} | {'Corr vs SP3':12s}")
print("-" * 90)

for filename, p, desc in candidates:
    assert len(p) == 30000
    assert not np.isnan(p).any()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert abs(p.mean() - 0.15235) < 1e-5
    
    corr = np.corrcoef(p, p_sp3)[0, 1]
    print(f"{filename:40s} | {p.mean():.5f} | {p.min():.6f} | {p.max():.6f} | {corr:12.6f}")
    
    sub = pd.DataFrame({'ID': test_ids, 'Target': p})
    sub.to_csv(ROOT / 'submissions' / filename, index=False)
    sub.to_csv(desktop_dir / filename, index=False)
    print(f" -> Exported to: {desktop_dir / filename}")
    print(f"    Strategy: {desc}\n")

print("=" * 90)
print("V40 DUAL-PEAK PODIUM MASTER FILES READY ON DESKTOP!")
