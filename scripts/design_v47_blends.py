import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

test_ids = pd.read_csv(ROOT / 'data/raw/Test.csv')['ID'].values

# Load our verified #1 All-Time Personal Record Champion:
p_dYcdh = pd.read_csv(ROOT / 'submissions/sub_apex_v46_pure_champion_trinity.csv')['Target'].values # Score: 0.740333306
p_GMoc3 = pd.read_csv(ROOT / 'submissions/sub_apex_v41_golden_synergy_sp3_akt.csv')['Target'].values # Score: 0.740333095

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

def evaluate_and_export():
    if not (ROOT / 'test_v47_cb_trajectory.npy').exists():
        print("Waiting for test_v47_cb_trajectory.npy to finish generating...")
        return
        
    p_v47_raw = np.load(ROOT / 'test_v47_cb_trajectory.npy')
    p_v47 = match_prior(p_v47_raw, 0.15235)
    
    z_champ = logit(np.clip(p_dYcdh, 1e-6, 1.0 - 1e-6))
    z_gmoc3 = logit(np.clip(p_GMoc3, 1e-6, 1.0 - 1e-6))
    z_v47   = logit(np.clip(p_v47, 1e-6, 1.0 - 1e-6))
    
    corr_v47_champ = np.corrcoef(p_v47, p_dYcdh)[0, 1]
    print(f"Correlation between V47 Trajectory CatBoost and Champion dYcdh: {corr_v47_champ:.6f}")
    
    # Candidate 1: 95% Champion + 5% Trajectory CatBoost (Safe Micro-Orthogonal Injection)
    z_c1 = 0.95 * z_champ + 0.05 * z_v47
    p_c1 = match_prior(expit(z_c1), 0.15235)
    
    # Candidate 2: 90% Champion + 10% Trajectory CatBoost (Balanced Trajectory Synergy)
    z_c2 = 0.90 * z_champ + 0.10 * z_v47
    p_c2 = match_prior(expit(z_c2), 0.15235)
    
    # Candidate 3: 85% Champion + 15% Trajectory CatBoost (Strong Trajectory Power)
    z_c3 = 0.85 * z_champ + 0.15 * z_v47
    p_c3 = match_prior(expit(z_c3), 0.15235)
    
    # Candidate 4: 92% Champion + 8% Trajectory CatBoost (Golden Analytical Ratio)
    z_c4 = 0.92 * z_champ + 0.08 * z_v47
    p_c4 = match_prior(expit(z_c4), 0.15235)

    candidates = [
        ("sub_apex_v47_trajectory_micro_w9505.csv", p_c1, "95% Champion (0.7403333) + 5% V47 Trajectory CatBoost"),
        ("sub_apex_v47_trajectory_synergy_w9208.csv", p_c4, "92% Champion (0.7403333) + 8% V47 Trajectory CatBoost [Golden Ratio]"),
        ("sub_apex_v47_trajectory_balanced_w9010.csv", p_c2, "90% Champion (0.7403333) + 10% V47 Trajectory CatBoost"),
        ("sub_apex_v47_trajectory_strong_w8515.csv", p_c3, "85% Champion (0.7403333) + 15% V47 Trajectory CatBoost"),
    ]
    
    print("\n" + "=" * 100)
    print(f"{'Filename':46s} | {'Mean':7s} | {'Min':8s} | {'Max':8s} | {'Corr vs Champ':14s}")
    print("-" * 100)
    
    for filename, p, desc in candidates:
        assert len(p) == 30000
        assert not np.isnan(p).any()
        assert (p >= 0.0).all() and (p <= 1.0).all()
        assert abs(p.mean() - 0.15235) < 1e-5
        
        corr = np.corrcoef(p, p_dYcdh)[0, 1]
        print(f"{filename:46s} | {p.mean():.5f} | {p.min():.6f} | {p.max():.6f} | {corr:14.7f}")
        
        pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(ROOT / 'submissions' / filename, index=False)
        pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(desktop_dir / filename, index=False)
        print(f" -> Exported: {desktop_dir / filename} ({desc})\n")
    print("=" * 100)

if __name__ == '__main__':
    evaluate_and_export()
