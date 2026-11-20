import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test['ID'].values

# Load the verified leaderboard predictions:
p_sp3 = pd.read_csv(ROOT / 'submissions/sub_apex_v38_synergy_w90_9.csv')['Target'].values # SP3WhLbY: Score PB 0.740332678
p_7qu = pd.read_csv(ROOT / 'submissions/sub_apex_v38_synergy_w85_15.csv')['Target'].values # 7quVKE3Q: LogLoss Record 0.226919722
p_akt = pd.read_csv(ROOT / 'submissions/sub_apex_v39_master_synergy_w85_15.csv')['Target'].values # AktNAiUW: AUC PB 0.922914258
p_xt = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values # XtV4VAP8: AUC 0.922921132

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
z_xt  = logit(np.clip(p_xt, 1e-6, 1.0 - 1e-6))
z_v38 = logit(np.clip(p_v38_cal, 1e-6, 1.0 - 1e-6))

# Candidate 1: The Golden 50/50 Synergy between SP3WhLbY (Score PB 0.740332678) and AktNAiUW (AUC PB 0.922914258)
# Combining our two highest-scoring submissions directly on public test
z_golden_sp3_akt = 0.50 * z_sp3 + 0.50 * z_akt
p_golden_sp3_akt = match_prior(expit(z_golden_sp3_akt), 0.15235)

# Candidate 2: Fine-Tuned 91/09 Synergy (XtV4VAP8 + V38)
# Sits right at the analytical apex between 90/10 and 95/05
z_apex_9109 = 0.91 * z_xt + 0.09 * z_v38
p_apex_9109 = match_prior(expit(z_apex_9109), 0.15235)

# Candidate 3: Fine-Tuned 89/11 Synergy (XtV4VAP8 + V38)
z_apex_8911 = 0.89 * z_xt + 0.11 * z_v38
p_apex_8911 = match_prior(expit(z_apex_8911), 0.15235)

# Candidate 4: Gentle Micro-Sharpened SP3WhLbY (Slope 1.003 on SP3WhLbY)
p_sp3_s1003 = match_prior(expit(1.003 * z_sp3), 0.15235)

candidates = [
    ("sub_apex_v41_golden_synergy_sp3_akt.csv", p_golden_sp3_akt, "Golden 50/50 Blend: SP3WhLbY (Score PB) + AktNAiUW (AUC PB)"),
    ("sub_apex_v41_finetuned_w91_9.csv", p_apex_9109, "Fine-Tuned 91/09: XtV4VAP8 (91%) + V38 Neural (9%)"),
    ("sub_apex_v41_finetuned_w89_11.csv", p_apex_8911, "Fine-Tuned 89/11: XtV4VAP8 (89%) + V38 Neural (11%)"),
    ("sub_apex_v41_sp3_microsharp_s1003.csv", p_sp3_s1003, "Micro-Sharpened SP3WhLbY (Slope 1.003)"),
]

print("=" * 95)
print(f"{'Filename':45s} | {'Mean':7s} | {'Min':8s} | {'Max':8s} | {'Corr vs SP3':12s}")
print("-" * 95)

for filename, p, desc in candidates:
    assert len(p) == 30000
    assert not np.isnan(p).any()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert abs(p.mean() - 0.15235) < 1e-5
    
    corr = np.corrcoef(p, p_sp3)[0, 1]
    print(f"{filename:45s} | {p.mean():.5f} | {p.min():.6f} | {p.max():.6f} | {corr:12.6f}")
    
    sub = pd.DataFrame({'ID': test_ids, 'Target': p})
    sub.to_csv(ROOT / 'submissions' / filename, index=False)
    sub.to_csv(desktop_dir / filename, index=False)
    print(f" -> Exported to: {desktop_dir / filename}")
    print(f"    Strategy: {desc}\n")

print("=" * 95)
print("V41 GOLDEN SYNERGY SUBMISSIONS READY ON DESKTOP!")
