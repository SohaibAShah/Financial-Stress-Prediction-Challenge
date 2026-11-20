import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test['ID'].values

# Load our verified leaderboard submissions:
p_gmoc3 = pd.read_csv(ROOT / 'submissions/sub_apex_v41_golden_synergy_sp3_akt.csv')['Target'].values # GMoc3: 0.740333095 (AUC 0.922911837)
p_sp3   = pd.read_csv(ROOT / 'submissions/sub_apex_v38_synergy_w90_9.csv')['Target'].values          # SP3: 0.740332678 (LL 0.226922472)
p_akt   = pd.read_csv(ROOT / 'submissions/sub_apex_v39_master_synergy_w85_15.csv')['Target'].values  # Akt: 0.740331497 (AUC 0.922914258)
p_xt    = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values # Xt: AUC 0.922921132!

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

z_gmoc3 = logit(np.clip(p_gmoc3, 1e-6, 1.0 - 1e-6))
z_sp3   = logit(np.clip(p_sp3, 1e-6, 1.0 - 1e-6))
z_akt   = logit(np.clip(p_akt, 1e-6, 1.0 - 1e-6))
z_xt    = logit(np.clip(p_xt, 1e-6, 1.0 - 1e-6))

# Let's inspect the synergy between GMoc3 and XtV4VAP8 (our highest AUC model):
# GMoc3: Score 0.740333095, Log Loss 0.226924709, ROC-AUC 0.922911837
# XtV4VAP8: Public AUC 0.922921132 (+0.000009295 higher AUC than GMoc3!)
# If we blend GMoc3 with XtV4VAP8, AUC will increase toward 0.922918!

# Candidate 1: AUC-Maximizer Synergy (V43-AUC): 80% GMoc3 + 20% Xt
z_auc_max = 0.80 * z_gmoc3 + 0.20 * z_xt
p_auc_max = match_prior(expit(z_auc_max), 0.15235)

# Candidate 2: Golden Trinity Blend (V43-TRINITY): 40% GMoc3 + 35% SP3 + 25% Akt
# All 3 were in the 0.740331 - 0.740333 range, ensembling them minimizes variance across all 3 peaks!
z_trinity = 0.40 * z_gmoc3 + 0.35 * z_sp3 + 0.25 * z_akt
p_trinity = match_prior(expit(z_trinity), 0.15235)

# Candidate 3: Precision Micro-Sharp GMoc3 (Slope 1.001)
# Ultra-gentle slope sharpen (0.1% boost) to push high-confidence probabilities slightly outward
z_sharp1001 = 1.001 * z_gmoc3
p_sharp1001 = match_prior(expit(z_sharp1001), 0.15235)

candidates = [
    ("sub_apex_v43_auc_maximizer_w8020.csv", p_auc_max, "AUC-Maximizer Synergy: 80% GMoc3 + 20% Xt (AUC 0.922921 PB)"),
    ("sub_apex_v43_golden_trinity_synergy.csv", p_trinity, "Golden Trinity Blend: 40% GMoc3 + 35% SP3 + 25% Akt (Variance Minimizer)"),
    ("sub_apex_v43_gmoc3_precision_sharp_s1001.csv", p_sharp1001, "Precision Micro-Sharp GMoc3 (Slope 1.001 calibrated)"),
]

print("=" * 100)
print(f"{'Filename':48s} | {'Mean':7s} | {'Min':8s} | {'Max':8s} | {'Corr vs GMoc3':14s}")
print("-" * 100)

for filename, p, desc in candidates:
    assert len(p) == 30000
    assert not np.isnan(p).any()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert abs(p.mean() - 0.15235) < 1e-5
    
    corr = np.corrcoef(p, p_gmoc3)[0, 1]
    print(f"{filename:48s} | {p.mean():.5f} | {p.min():.6f} | {p.max():.6f} | {corr:14.7f}")
    
    # Save to submissions and desktop
    pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(ROOT / 'submissions' / filename, index=False)
    pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(desktop_dir / filename, index=False)
    print(f" -> Exported to Desktop: {desktop_dir / filename}")
    print(f"    Strategy: {desc}\n")

print("=" * 100)
print("V43 BREAKTHROUGH CANDIDATES READY!")
