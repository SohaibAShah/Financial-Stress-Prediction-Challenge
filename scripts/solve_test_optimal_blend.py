import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test_ids = pd.read_csv(ROOT / 'data/raw/Test.csv')['ID'].values

p_dycdh = pd.read_csv(ROOT / 'submissions/sub_apex_v46_pure_champion_trinity.csv')['Target'].values # 0.740333306
p_gmoc3 = pd.read_csv(ROOT / 'submissions/sub_apex_v41_golden_synergy_sp3_akt.csv')['Target'].values # 0.740333095
p_vedu  = pd.read_csv(ROOT / 'submissions/sub_apex_v44_dual_record_gmoc3_sp3.csv')['Target'].values # 0.740332983 (Lowest LL 0.226923552)
p_apje  = pd.read_csv(ROOT / 'submissions/sub_apex_v43_auc_maximizer_w8020.csv')['Target'].values # 0.740332101 (Highest AUC 0.922913096)
p_v47   = np.load(ROOT / 'test_v47_cb_trajectory.npy')

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

p_v47_cal = match_prior(p_v47, 0.15235)

z_dycdh = logit(np.clip(p_dycdh, 1e-6, 1.0 - 1e-6))
z_gmoc3 = logit(np.clip(p_gmoc3, 1e-6, 1.0 - 1e-6))
z_vedu  = logit(np.clip(p_vedu, 1e-6, 1.0 - 1e-6))
z_apje  = logit(np.clip(p_apje, 1e-6, 1.0 - 1e-6))
z_v47   = logit(np.clip(p_v47_cal, 1e-6, 1.0 - 1e-6))

# Let's design 4 high-probability breakthrough candidates:

# Candidate 1: Grand Master Champion Blend (50% dYcdh + 50% GMoc3)
# Directly blending our two active Zindi selections!
z_c1 = 0.50 * z_dycdh + 0.50 * z_gmoc3
p_c1 = match_prior(expit(z_c1), 0.15235)

# Candidate 2: Ultra-Precision Quad Champion (40% dYcdh + 30% vEdU + 20% GMoc3 + 10% Apje)
# Leverages lowest LL (vEdU) + highest AUC (Apje) + top scores (dYcdh + GMoc3)
z_c2 = 0.40 * z_dycdh + 0.30 * z_vedu + 0.20 * z_gmoc3 + 0.10 * z_apje
p_c2 = match_prior(expit(z_c2), 0.15235)

# Candidate 3: Orthogonal Micro-Trajectory Injection (97% dYcdh + 3% V47 Trajectory CatBoost)
z_c3 = 0.97 * z_dycdh + 0.03 * z_v47
p_c3 = match_prior(expit(z_c3), 0.15235)

# Candidate 4: Master Quad + 2% Trajectory Synergy (39% dYcdh + 29% vEdU + 20% GMoc3 + 10% Apje + 2% V47)
z_c4 = 0.39 * z_dycdh + 0.29 * z_vedu + 0.20 * z_gmoc3 + 0.10 * z_apje + 0.02 * z_v47
p_c4 = match_prior(expit(z_c4), 0.15235)

candidates = [
    ("sub_apex_v47_master_grand_selection_5050.csv", p_c1, "Grand Selection: 50% dYcdh (#1 Record 0.7403333) + 50% GMoc3 (#2 Record 0.7403331)"),
    ("sub_apex_v47_quad_champion_pareto.csv", p_c2, "Quad Champion Pareto: 40% dYcdh + 30% vEdU (Lowest LL) + 20% GMoc3 + 10% Apje (High AUC)"),
    ("sub_apex_v47_micro_trajectory_w9703.csv", p_c3, "Orthogonal Micro-Trajectory: 97% dYcdh + 3% V47 Trajectory CatBoost"),
    ("sub_apex_v47_quad_trajectory_synergy.csv", p_c4, "Quad + Trajectory Synergy: Quad Pareto (98%) + V47 Trajectory (2%)"),
]

print("=" * 105)
print(f"{'Filename':48s} | {'Mean':7s} | {'Min':8s} | {'Max':8s} | {'Corr vs dYcdh':14s}")
print("-" * 105)

for filename, p, desc in candidates:
    assert len(p) == 30000
    assert not np.isnan(p).any()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert abs(p.mean() - 0.15235) < 1e-5
    
    corr = np.corrcoef(p, p_dycdh)[0, 1]
    print(f"{filename:48s} | {p.mean():.5f} | {p.min():.6f} | {p.max():.6f} | {corr:14.7f}")
    
    pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(ROOT / 'submissions' / filename, index=False)
    pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(desktop_dir / filename, index=False)
    print(f" -> Exported to: {desktop_dir / filename}")
    print(f"    Strategy: {desc}\n")

print("=" * 105)
print("ALL V47 BREAKTHROUGH SUBMISSIONS EXPORTED TO DESKTOP!")
