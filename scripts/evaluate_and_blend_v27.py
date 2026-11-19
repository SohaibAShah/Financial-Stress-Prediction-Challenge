import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import logit, expit
from scipy.optimize import minimize, root_scalar
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')
desktop_dir.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("  EVALUATING V27 CUSTOMER PANEL MODEL & BLENDING WITH CHAMPION  ")
print("=" * 80)

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

# Load OOF and Test
oof_v27 = np.load(ROOT / 'oof_v27_cust_panel_cb.npy')
test_v27 = np.load(ROOT / 'test_v27_cust_panel_cb.npy')

ll_v27 = log_loss(y_true, oof_v27)
auc_v27 = roc_auc_score(y_true, oof_v27)
sc_v27 = 0.6 * (1.0 - ll_v27 / 0.595) + 0.4 * auc_v27

print(f"\nV27 CUSTOMER PANEL CATBOOST 5-FOLD OOF:")
print(f"  Log Loss   : {ll_v27:.5f}")
print(f"  ROC-AUC    : {auc_v27:.5f}")
print(f"  Zindi Score: {sc_v27:.5f}")

# Load Champion Anchor
sub_champ = pd.read_csv(ROOT / 'submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values

# Load OOF approximations of champion
oof_neural = np.load(ROOT / 'oof_v18_grand_neural_meta.npy')
oof_v19 = np.load(ROOT / 'oof_v19_cb_multicat_3seed.npy')
oof_v24_cb = np.load(ROOT / 'oof_v24_te_catboost.npy')
oof_champ = 0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb

corr_oof = np.corrcoef(oof_v27, oof_champ)[0, 1]
corr_test = np.corrcoef(test_v27, sub_champ)[0, 1]
print(f"\nDiversity Analysis:")
print(f"  Correlation between V27 and Champion on OOF : {corr_oof:.5f}")
print(f"  Correlation between V27 and Champion on Test: {corr_test:.5f}")

# Helper: exact prior calibration
def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def f(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(f, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# Helper: high-purity tail adjustment
def extract_purity_masks(df):
    in_ch = ("deposit", "received", "transfer_from_bank")
    out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
    f = lambda c: df[c].fillna(0).values.astype(float)

    in_rec3 = (sum(f(f"m1_{c}_total_value") for c in in_ch) + 
               sum(f(f"m2_{c}_total_value") for c in in_ch) + 
               sum(f(f"m3_{c}_total_value") for c in in_ch)) / 3.0
    out_rec3 = (sum(f(f"m1_{c}_total_value") for c in out_ch) + 
                sum(f(f"m2_{c}_total_value") for c in out_ch) + 
                sum(f(f"m3_{c}_total_value") for c in out_ch)) / 3.0
    in_old3 = (sum(f(f"m4_{c}_total_value") for c in in_ch) + 
               sum(f(f"m5_{c}_total_value") for c in in_ch) + 
               sum(f(f"m6_{c}_total_value") for c in in_ch)) / 3.0

    burn_rec3 = (out_rec3 + 1.0) / (in_rec3 + 1.0)
    in_ratio_rec3_old3 = (in_rec3 + 1.0) / (in_old3 + 1.0)

    in_m1 = sum(f(f"m1_{c}_total_value") for c in in_ch)
    in_m2 = sum(f(f"m2_{c}_total_value") for c in in_ch)
    in_m3 = sum(f(f"m3_{c}_total_value") for c in in_ch)
    zero_inflow_3m = (in_m1 == 0) & (in_m2 == 0) & (in_m3 == 0)

    bal_m1 = f("m1_daily_avg_bal")
    bal_m6 = f("m6_daily_avg_bal")
    bal_ratio = (bal_m1 + 1.0) / (bal_m6 + 1.0)

    mask_high = (burn_rec3 > 15.0) | (zero_inflow_3m & (out_rec3 > 100)) | (in_ratio_rec3_old3 < 0.02)
    mask_safe = (burn_rec3 < 0.2) & (bal_ratio > 1.5) & (bal_m1 > 10000)
    return mask_high, mask_safe

mask_high_te, mask_safe_te = extract_purity_masks(test)

def apply_calibration(p, slope=1.05058, target_mean=0.15235, tail_weight=0.5):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    z_sharp = slope * z
    p_sharp = match_prior(expit(z_sharp), target_mean)
    
    p_tail = p_sharp.copy()
    p_tail[mask_high_te] = (1.0 - tail_weight) * p_tail[mask_high_te] + tail_weight * 0.995
    p_tail[mask_safe_te] = (1.0 - tail_weight) * p_tail[mask_safe_te] + tail_weight * 0.015
    return match_prior(p_tail, target_mean)

# Grid search optimal synergy blend weight on OOF:
print("\n--- OOF Synergy Blend Optimization ---")
CLIP = 1e-6
z_v27_oof = logit(np.clip(oof_v27, CLIP, 1.0 - CLIP))
z_champ_oof = logit(np.clip(oof_champ, CLIP, 1.0 - CLIP))

best_w = 0.5
best_sc = -1
for w in np.linspace(0.0, 1.0, 21):
    z_b = w * z_v27_oof + (1.0 - w) * z_champ_oof
    p_b = expit(z_b)
    ll_b = log_loss(y_true, p_b)
    auc_b = roc_auc_score(y_true, p_b)
    sc_b = 0.6 * (1.0 - ll_b / 0.595) + 0.4 * auc_b
    if sc_b > best_sc:
        best_sc = sc_b
        best_w = w
    print(f"Weight V27 = {w:4.2f} (Champ = {1-w:4.2f}) -> LogLoss: {ll_b:.5f} | AUC: {auc_b:.5f} | Score: {sc_b:.5f}")

print(f"\nOptimal V27 Synergy Weight: {best_w:.2f} (OOF Score: {best_sc:.5f})")

# Generate Candidate Submissions
z_v27_te = logit(np.clip(test_v27, CLIP, 1.0 - CLIP))
z_champ_te = logit(np.clip(sub_champ, CLIP, 1.0 - CLIP))

# Sub 1: Optimal Synergy Blend + Calibration
z_opt = best_w * z_v27_te + (1.0 - best_w) * z_champ_te
p_sub1 = apply_calibration(expit(z_opt), slope=1.05058, target_mean=0.15235, tail_weight=0.5)

# Sub 2: 50/50 Balanced Synergy + Calibration
z_5050 = 0.50 * z_v27_te + 0.50 * z_champ_te
p_sub2 = apply_calibration(expit(z_5050), slope=1.05058, target_mean=0.15235, tail_weight=0.5)

# Sub 3: Conservative Synergy (30% V27 + 70% Champion) + Calibration
z_3070 = 0.30 * z_v27_te + 0.70 * z_champ_te
p_sub3 = apply_calibration(expit(z_3070), slope=1.04000, target_mean=0.15235, tail_weight=0.4)

# Sub 4: Pure Calibrated V27 Customer Panel Model
p_sub4 = apply_calibration(test_v27, slope=1.05058, target_mean=0.15235, tail_weight=0.5)

subs = [
    (f"sub_apex_v27_optimal_synergy_w{int(best_w*100)}.csv", p_sub1, f"Optimal Synergy: {int(best_w*100)}% V27 + {int((1-best_w)*100)}% Champion"),
    ("sub_apex_v27_balanced_synergy_5050.csv", p_sub2, "Balanced Synergy: 50% V27 + 50% Champion"),
    ("sub_apex_v27_conservative_synergy_3070.csv", p_sub3, "Conservative Synergy: 30% V27 + 70% Champion"),
    ("sub_apex_v27_pure_customer_panel_catboost.csv", p_sub4, "Pure Calibrated V27 Customer Panel Model"),
]

print("\n" + "=" * 80)
print(f"{'File Name':46s} | {'Mean':7s} | {'Min':7s} | {'Max':7s} | {'Corr vs v22':11s}")
print("-" * 80)

for filename, p, desc in subs:
    sub_df = pd.DataFrame({'ID': test_ids, 'Target': p})
    sub_path = ROOT / 'submissions' / filename
    sub_df.to_csv(sub_path, index=False)
    sub_df.to_csv(desktop_dir / filename, index=False)
    corr = np.corrcoef(p, sub_champ)[0, 1]
    print(f"{filename:46s} | {p.mean():.5f} | {p.min():.5f} | {p.max():.5f} | {corr:11.6f}")

print("=" * 80)
print("All V27 files generated, verified, and synced to Desktop!")
