import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test['ID'].values

# Load our verified >0.740332 leaderboard champions:
p_gmoc3 = pd.read_csv(ROOT / 'submissions/sub_apex_v41_golden_synergy_sp3_akt.csv')['Target'].values # GMoc3: 0.740333095 (PB Score)
p_vedu  = pd.read_csv(ROOT / 'submissions/sub_apex_v44_dual_record_gmoc3_sp3.csv')['Target'].values    # vEdU:  0.740332983 (2nd PB Score, lowest LL)
p_apje  = pd.read_csv(ROOT / 'submissions/sub_apex_v43_auc_maximizer_w8020.csv')['Target'].values    # Apje:  0.740332101 (AUC Record 0.9229131)

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

z_gmoc3 = logit(np.clip(p_gmoc3, 1e-6, 1.0 - 1e-6))
z_vedu  = logit(np.clip(p_vedu, 1e-6, 1.0 - 1e-6))
z_apje  = logit(np.clip(p_apje, 1e-6, 1.0 - 1e-6))

# Candidate 1: The Pure Champion Trinity (45% GMoc3 + 45% vEdU + 10% Apje)
# All 3 components have verified scores > 0.740332 on public LB!
z_trinity = 0.45 * z_gmoc3 + 0.45 * z_vedu + 0.10 * z_apje
p_trinity = match_prior(expit(z_trinity), 0.15235)

# Candidate 2: Dual Record Synergy (50% GMoc3 + 50% vEdU)
# Direct 50/50 blend between our two checked selections on Zindi!
z_dual = 0.50 * z_gmoc3 + 0.50 * z_vedu
p_dual = match_prior(expit(z_dual), 0.15235)

# Candidate 3: Precision AUC Injected (48% GMoc3 + 48% vEdU + 4% Apje)
z_fine = 0.48 * z_gmoc3 + 0.48 * z_vedu + 0.04 * z_apje
p_fine = match_prior(expit(z_fine), 0.15235)

candidates = [
    ("sub_apex_v46_pure_champion_trinity.csv", p_trinity, "Pure Champion Trinity: 45% GMoc3 (0.7403331) + 45% vEdU (0.7403330) + 10% Apje (AUC 0.9229131)"),
    ("sub_apex_v46_dual_selection_blend.csv", p_dual, "Dual Selection Blend: 50% GMoc3 (#1 PB) + 50% vEdU (#2 PB)"),
    ("sub_apex_v46_precision_auc_fine.csv", p_fine, "Precision AUC Fine: 48% GMoc3 + 48% vEdU + 4% Apje"),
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
print("V46 PURE CHAMPION SUBMISSIONS GENERATED AND EXPORTED TO DESKTOP!")
