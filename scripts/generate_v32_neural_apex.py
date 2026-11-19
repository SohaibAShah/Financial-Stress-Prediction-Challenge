import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test['ID'].values

# 1. Load Current All-Time Personal Best
# XtV4VAP8 (sub_apex_v31_asymmetric_apex_w6040.csv) -> Score: 0.740325099 (Rank #19)
p_cur_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values

# 2. Load Neural & Tree Component Predictions
test_neural = np.load(ROOT / 'test_v18_grand_neural_meta.npy')
test_v19 = np.load(ROOT / 'test_v19_cb_multicat_3seed.npy')
test_v24_cb = np.load(ROOT / 'test_v24_te_catboost.npy')

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# 3. Construct Neural-Dominant Predictions (59% Neural, 31.5% V19 CB, 9.5% V24 CB)
z_neu = logit(np.clip(test_neural, 1e-6, 1.0 - 1e-6))
z_v19 = logit(np.clip(test_v19, 1e-6, 1.0 - 1e-6))
z_v24 = logit(np.clip(test_v24_cb, 1e-6, 1.0 - 1e-6))

z_nd = 0.59 * z_neu + 0.315 * z_v19 + 0.095 * z_v24
p_nd = match_prior(expit(1.05058 * z_nd), 0.15235)

# Candidate 1: Pure Neural-Dominant Apex (Optimal 59/31.5/9.5 architecture)
p_cand1 = p_nd

# Candidate 2: Golden Neural Synergy (50% Current PB XtV4VAP8 + 50% Neural-Dominant)
z_pb = logit(np.clip(p_cur_pb, 1e-6, 1.0 - 1e-6))
z_syn_5050 = 0.50 * z_pb + 0.50 * z_nd
p_cand2 = match_prior(expit(z_syn_5050), 0.15235)

# Candidate 3: Conservative Neural Anchor (70% Current PB XtV4VAP8 + 30% Neural-Dominant)
z_syn_7030 = 0.70 * z_pb + 0.30 * z_nd
p_cand3 = match_prior(expit(z_syn_7030), 0.15235)

candidates = [
    ("sub_apex_v32_neural_synergy_5050.csv", p_cand2, "Neural Synergy 50/50: 50% All-Time PB (XtV4VAP8) + 50% Neural-Dominant Optimum"),
    ("sub_apex_v32_neural_synergy_7030.csv", p_cand3, "Conservative Neural Synergy: 70% PB (XtV4VAP8) + 30% Neural-Dominant"),
    ("sub_apex_v32_pure_neural_dominant.csv", p_cand1, "Pure Neural-Dominant Apex (59% Grand Neural + 31.5% V19 CB + 9.5% V24 CB)"),
]

print("=" * 90)
print(f"{'Filename':44s} | {'Mean':7s} | {'Min':8s} | {'Max':8s} | {'Corr vs XtV4VAP8':17s}")
print("-" * 90)

for filename, p, desc in candidates:
    assert len(p) == 30000
    assert not np.isnan(p).any()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert abs(p.mean() - 0.15235) < 1e-5
    
    corr_pb = np.corrcoef(p, p_cur_pb)[0, 1]
    print(f"{filename:44s} | {p.mean():.5f} | {p.min():.6f} | {p.max():.6f} | {corr_pb:.6f}")
    
    sub = pd.DataFrame({'ID': test_ids, 'Target': p})
    sub.to_csv(ROOT / 'submissions' / filename, index=False)
    sub.to_csv(desktop_dir / filename, index=False)
    print(f" -> Saved to: {ROOT / 'submissions' / filename}")
    print(f" -> Exported to Windows Desktop: {desktop_dir / filename}")
    print(f"    Description: {desc}\n")

print("=" * 90)
print("ALL V32 CANDIDATES GENERATED, VALIDATED, AND EXPORTED TO DESKTOP!")
