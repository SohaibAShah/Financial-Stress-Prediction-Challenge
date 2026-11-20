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
p_gmoc3 = pd.read_csv(ROOT / 'submissions/sub_apex_v41_golden_synergy_sp3_akt.csv')['Target'].values # GMoc3whH: Score Record 0.740333095
p_sp3   = pd.read_csv(ROOT / 'submissions/sub_apex_v38_synergy_w90_9.csv')['Target'].values          # SP3WhLbY: Score PB 0.740332678
p_7qu   = pd.read_csv(ROOT / 'submissions/sub_apex_v38_synergy_w85_15.csv')['Target'].values          # 7quVKE3Q: LogLoss Record 0.226919722
p_akt   = pd.read_csv(ROOT / 'submissions/sub_apex_v39_master_synergy_w85_15.csv')['Target'].values  # AktNAiUW: AUC PB 0.922914258

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

z_gmoc3 = logit(np.clip(p_gmoc3, 1e-6, 1.0 - 1e-6))
z_sp3   = logit(np.clip(p_sp3, 1e-6, 1.0 - 1e-6))
z_7qu   = logit(np.clip(p_7qu, 1e-6, 1.0 - 1e-6))
z_akt   = logit(np.clip(p_akt, 1e-6, 1.0 - 1e-6))

# Strategy 1: The "Triple Crown" Synergy (V42-TC)
# 60% GMoc3whH (All-time Score Champion) + 40% 7quVKE3Q (All-time LogLoss Record)
# Pulls LogLoss down toward 0.226920 while anchoring on GMoc3's peak ROC-AUC
z_tc_6040 = 0.60 * z_gmoc3 + 0.40 * z_7qu
p_tc_6040 = match_prior(expit(z_tc_6040), 0.15235)

# Strategy 2: Gentle LogLoss Booster (V42-LL75)
# 75% GMoc3whH + 25% 7quVKE3Q
z_ll_7525 = 0.75 * z_gmoc3 + 0.25 * z_7qu
p_ll_7525 = match_prior(expit(z_ll_7525), 0.15235)

# Strategy 3: Tri-Champion Convex Optimization (V42-TRI)
# 45% GMoc3whH (Score PB) + 30% 7quVKE3Q (LL Record) + 25% AktNAiUW (AUC Record)
z_tri = 0.45 * z_gmoc3 + 0.30 * z_7qu + 0.25 * z_akt
p_tri = match_prior(expit(z_tri), 0.15235)

# Strategy 4: Micro-Sharpened GMoc3whH (Slope 1.002)
# Since GMoc3whH is our new all-time high, a 0.2% slope sharpen sharpens confident positives
z_sharp = 1.002 * z_gmoc3
p_sharp = match_prior(expit(z_sharp), 0.15235)

candidates = [
    ("sub_apex_v42_tri_champion_synergy.csv", p_tri, "Tri-Champion Blend: 45% GMoc3 + 30% 7qu (LL PB) + 25% Akt (AUC PB)"),
    ("sub_apex_v42_logloss_record_booster_w75_25.csv", p_ll_7525, "LogLoss Record Booster: 75% GMoc3 (Score PB) + 25% 7qu (LL Record)"),
    ("sub_apex_v42_triple_crown_w60_40.csv", p_tc_6040, "Triple Crown: 60% GMoc3 + 40% 7qu (Direct LogLoss Compression)"),
    ("sub_apex_v42_gmoc3_microsharp_s1002.csv", p_sharp, "Micro-Sharpened GMoc3whH (Slope 1.002 calibrated)"),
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
print("V42 CANDIDATES READY FOR IMMEDIATE SUBMISSION!")
