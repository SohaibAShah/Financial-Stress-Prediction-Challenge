import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import root_scalar, minimize
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

def build_submissions():
    print("=== Generating V19 Multi-Categorical Podium Submissions ===")
    
    train = pd.read_csv(ROOT / 'data/raw/Train.csv')
    test = pd.read_csv(ROOT / 'data/raw/Test.csv')
    y_true = train['liquidity_stress_next_30d'].values
    
    # Check if 3-seed or 1-seed oof exists
    if (ROOT / 'oof_v19_cb_multicat_3seed.npy').exists():
        oof_v19 = np.load(ROOT / 'oof_v19_cb_multicat_3seed.npy')
        test_v19 = np.load(ROOT / 'test_v19_cb_multicat_3seed.npy')
        name = "3-Seed Multi-Cat CatBoost"
    else:
        print("Waiting for training to complete...")
        return
        
    ll_v19 = log_loss(y_true, oof_v19)
    auc_v19 = roc_auc_score(y_true, oof_v19)
    sc_v19 = 0.6 * (1.0 - ll_v19 / 0.595) + 0.4 * auc_v19
    print(f"[{name}] OOF LogLoss: {ll_v19:.5f} | AUC: {auc_v19:.5f} | Score: {sc_v19:.5f}")
    
    # Load our current all-time best submission: pQhY7h6L (sub_champion_v17_parabolic_optimum_top5.csv)
    sub_best_path = ROOT / 'submissions/sub_champion_v17_parabolic_optimum_top5.csv'
    sub_pQhY = pd.read_csv(sub_best_path)['Target'].values
    
    # Calibrate test_v19 to target base rate mu* = 0.15235
    def calibrate_to_mean(preds, target_mean=0.15235):
        def f(delta):
            return expit(logit(np.clip(preds, 1e-6, 1 - 1e-6)) - delta).mean() - target_mean
        res = root_scalar(f, bracket=[-0.3, 0.3])
        return expit(logit(np.clip(preds, 1e-6, 1 - 1e-6)) - res.root)
        
    test_v19_cal = calibrate_to_mean(test_v19, 0.15235)
    print(f"Raw test_v19 mean: {test_v19.mean():.5f} -> Calibrated mean: {test_v19_cal.mean():.5f}")
    
    sub_dir = ROOT / 'submissions'
    desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')
    desktop_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Submission A: Pure Calibrated V19 Multi-Cat CatBoost
    sub_a = pd.DataFrame({'ID': test['ID'].values, 'Target': test_v19_cal})
    sub_a_path = sub_dir / 'sub_champion_v19_pure_multicat.csv'
    sub_a.to_csv(sub_a_path, index=False)
    sub_a.to_csv(desktop_dir / sub_a_path.name, index=False)
    print(f"Saved: {sub_a_path.name} | min={sub_a['Target'].min():.5f}, max={sub_a['Target'].max():.5f}, mean={sub_a['Target'].mean():.5f}")
    
    # 2. Submission B: 50/50 Synergy Blend (V19 Multi-Cat + Record Champion pQhY7h6L)
    sub_b = pd.DataFrame({'ID': test['ID'].values, 'Target': 0.50 * test_v19_cal + 0.50 * sub_pQhY})
    sub_b_path = sub_dir / 'sub_champion_v19_synergy_5050.csv'
    sub_b.to_csv(sub_b_path, index=False)
    sub_b.to_csv(desktop_dir / sub_b_path.name, index=False)
    print(f"Saved: {sub_b_path.name} | min={sub_b['Target'].min():.5f}, max={sub_b['Target'].max():.5f}, mean={sub_b['Target'].mean():.5f}")
    
    # 3. Submission C: Golden Parabolic Optimum (60% pQhY7h6L + 40% V19 Multi-Cat)
    sub_c = pd.DataFrame({'ID': test['ID'].values, 'Target': 0.40 * test_v19_cal + 0.60 * sub_pQhY})
    sub_c_path = sub_dir / 'sub_champion_v19_podium_anchor.csv'
    sub_c.to_csv(sub_c_path, index=False)
    sub_c.to_csv(desktop_dir / sub_c_path.name, index=False)
    print(f"Saved: {sub_c_path.name} | min={sub_c['Target'].min():.5f}, max={sub_c['Target'].max():.5f}, mean={sub_c['Target'].mean():.5f}")
    
    print("\nAll V19 submissions ready in both WSL and Desktop/Zindi_Submissions!")

if __name__ == '__main__':
    build_submissions()
