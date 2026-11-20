import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test['ID'].values

# Load our top verified leaderboard submissions:
p_gmoc3 = pd.read_csv(ROOT / 'submissions/sub_apex_v41_golden_synergy_sp3_akt.csv')['Target'].values # GMoc3whH: 0.740333095 (PB Score)
p_sp3   = pd.read_csv(ROOT / 'submissions/sub_apex_v38_synergy_w90_9.csv')['Target'].values          # SP3WhLbY: 0.740332678 (Tight LogLoss)
p_apje  = pd.read_csv(ROOT / 'submissions/sub_apex_v43_auc_maximizer_w8020.csv')['Target'].values    # Apje2vkr: 0.740332101 (AUC 0.9229131)

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

z_gmoc3 = logit(np.clip(p_gmoc3, 1e-6, 1.0 - 1e-6))
z_sp3   = logit(np.clip(p_sp3, 1e-6, 1.0 - 1e-6))
z_apje  = logit(np.clip(p_apje, 1e-6, 1.0 - 1e-6))

# Strategy 1: The "Tri-Peak Golden Mean" (V44-TRI-PEAK)
# Equal blend of our 3 highest-scoring submissions ever (0.740333095, 0.740332678, 0.740332101)
# This provides maximum variance cancellation across all 3 top-tier models!
z_tri_peak = (z_gmoc3 + z_sp3 + z_apje) / 3.0
p_tri_peak = match_prior(expit(z_tri_peak), 0.15235)

# Strategy 2: Weighted Peak Synergy (50% GMoc3 + 30% SP3 + 20% Apje)
z_w_peak = 0.50 * z_gmoc3 + 0.30 * z_sp3 + 0.20 * z_apje
p_w_peak = match_prior(expit(z_w_peak), 0.15235)

# Strategy 3: Dynamic 50/50 Dual Record (GMoc3 Score PB + SP3 Tight LogLoss)
z_gm_sp3 = 0.50 * z_gmoc3 + 0.50 * z_sp3
p_gm_sp3 = match_prior(expit(z_gm_sp3), 0.15235)

candidates = [
    ("sub_apex_v44_tri_peak_golden_mean.csv", p_tri_peak, "Tri-Peak Golden Mean: 33.3% GMoc3 + 33.3% SP3 + 33.3% Apje"),
    ("sub_apex_v44_weighted_peak_synergy.csv", p_w_peak, "Weighted Peak: 50% GMoc3 + 30% SP3 + 20% Apje"),
    ("sub_apex_v44_dual_record_gmoc3_sp3.csv", p_gm_sp3, "Dual Record: 50% GMoc3 (0.7403331) + 50% SP3 (0.7403327)"),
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
    
    pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(ROOT / 'submissions' / filename, index=False)
    pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(desktop_dir / filename, index=False)
    print(f" -> Exported to Desktop: {desktop_dir / filename}")
    print(f"    Strategy: {desc}\n")

print("=" * 100)
print("V44 TRI-PEAK CANDIDATES READY!")
