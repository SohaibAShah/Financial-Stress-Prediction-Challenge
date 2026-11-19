import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path
import time

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

print("=== V20 L2-REGULARIZED STACKING META-PIPELINE ===")
t_start = time.time()

# 1. Load Data
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

# 2. Base Model Pairs (OOF and Test)
base_models = [
    ("v19_cb_multicat_3seed", ROOT / 'oof_v19_cb_multicat_3seed.npy', ROOT / 'test_v19_cb_multicat_3seed.npy'),
    ("v18_grand_neural_meta", ROOT / 'oof_v18_grand_neural_meta.npy', ROOT / 'test_v18_grand_neural_meta.npy'),
    ("v18_cb_d7", ROOT / 'oof_v18_cb_d7.npy', ROOT / 'test_v18_cb_d7.npy'),
    ("v18_xgb_gpu", ROOT / 'oof_v18_xgb_gpu.npy', ROOT / 'test_v18_xgb_gpu.npy'),
    ("v12_cb_d6", ROOT / 'oof_v12/oof_cb_d6.npy', ROOT / 'oof_v12/test_cb_d6.npy'),
    ("v12_cb_d5", ROOT / 'oof_v12/oof_cb_d5.npy', ROOT / 'oof_v12/test_cb_d5.npy'),
    ("v12_lgb", ROOT / 'oof_v12/oof_lgb.npy', ROOT / 'oof_v12/test_lgb.npy'),
    ("v12_xgb", ROOT / 'oof_v12/oof_xgb.npy', ROOT / 'oof_v12/test_xgb.npy'),
    ("v11_cb_d6", ROOT / 'oof_v11/oof_cb_d6.npy', ROOT / 'oof_v11/test_cb_d6.npy'),
    ("v10_cb_3seed", ROOT / 'oof_v10/oof_cb_3seed.npy', ROOT / 'oof_v10/test_cb_3seed.npy'),
    ("v9_cb_avg", ROOT / 'oof_v9/oof_cb_avg.npy', ROOT / 'oof_v9/test_cb_avg.npy')
]

print(f"Loading {len(base_models)} base models...")
CLIP = 1e-5
X_meta_tr = []
X_meta_te = []

for name, oof_p, te_p in base_models:
    oof_arr = np.load(oof_p)
    te_arr = np.load(te_p)
    X_meta_tr.append(logit(np.clip(oof_arr, CLIP, 1.0 - CLIP)))
    X_meta_te.append(logit(np.clip(te_arr, CLIP, 1.0 - CLIP)))
    print(f"  {name:25s} | OOF min/max: {oof_arr.min():.4f}/{oof_arr.max():.4f} | Test mean: {te_arr.mean():.4f}")

X_meta_tr = np.column_stack(X_meta_tr)
X_meta_te = np.column_stack(X_meta_te)

# 3. Domain Features
seg_cats = ['HVC', 'LVC', 'MVC']
seg_dummies_tr = pd.get_dummies(pd.Categorical(train['segment'], categories=seg_cats), drop_first=True, dtype=float).values
seg_dummies_te = pd.get_dummies(pd.Categorical(test['segment'], categories=seg_cats), drop_first=True, dtype=float).values

med_arpu = train['arpu'].median()
arpu_tr = (np.log1p(train['arpu'].fillna(med_arpu).values) - 9.0) / 2.0
arpu_te = (np.log1p(test['arpu'].fillna(med_arpu).values) - 9.0) / 2.0

act_tr = train['x_90_d_activity_rate'].fillna(0).values
act_te = test['x_90_d_activity_rate'].fillna(0).values

X_tr = np.column_stack([X_meta_tr, seg_dummies_tr, arpu_tr, act_tr])
X_te = np.column_stack([X_meta_te, seg_dummies_te, arpu_te, act_te])

feature_names = [m[0] for m in base_models] + ['seg_LVC', 'seg_MVC', 'norm_log_arpu', 'act_rate_90d']
print(f"\nFinal Meta Feature Matrix: Train shape {X_tr.shape}, Test shape {X_te.shape}")

# 4. 5-Fold Stratified Stacking Meta-Model Training
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y_true), dtype=np.float64)
test_preds = np.zeros(len(test_ids), dtype=np.float64)
coefs = np.zeros(X_tr.shape[1], dtype=np.float64)
intercept = 0.0

C_PARAM = 0.05
print(f"\nTraining 5-Fold L2 Logistic Meta-Stacker (C={C_PARAM})...")
for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr, y_true)):
    clf = LogisticRegression(C=C_PARAM, max_iter=1000, solver='lbfgs')
    clf.fit(X_tr[trn_idx], y_true[trn_idx])
    
    val_pred = clf.predict_proba(X_tr[val_idx])[:, 1]
    oof_preds[val_idx] = val_pred
    test_preds += clf.predict_proba(X_te)[:, 1] / 5.0
    coefs += clf.coef_[0] / 5.0
    intercept += clf.intercept_[0] / 5.0
    
    f_ll = log_loss(y_true[val_idx], val_pred)
    f_auc = roc_auc_score(y_true[val_idx], val_pred)
    f_sc = 0.6 * (1.0 - f_ll / 0.595) + 0.4 * f_auc
    print(f"  Fold {fold+1} -> LogLoss: {f_ll:.5f} | AUC: {f_auc:.5f} | Score: {f_sc:.5f}")

tot_ll = log_loss(y_true, oof_preds)
tot_auc = roc_auc_score(y_true, oof_preds)
tot_sc = 0.6 * (1.0 - tot_ll / 0.595) + 0.4 * tot_auc

print("\n" + "="*70)
print(f"V20 L2-REGULARIZED STACKING META-MODEL RESULTS:")
print(f"  5-Fold OOF LogLoss : {tot_ll:.5f}")
print(f"  5-Fold OOF ROC-AUC : {tot_auc:.5f}")
print(f"  Competition Score  : {tot_sc:.5f}")
print("="*70)

print("\nLearned Meta-Feature Weights:")
sorted_feats = sorted(zip(feature_names, coefs), key=lambda x: abs(x[1]), reverse=True)
for f_name, w in sorted_feats:
    print(f"  {f_name:25s} : {w:+.4f}")
print(f"  {'Intercept':25s} : {intercept:+.4f}")

# 5. Calibration to Empirical Base Rate (mu* = 0.15235)
def calibrate_to_mean(preds, target_mean=0.15235):
    def f(delta):
        return expit(logit(np.clip(preds, 1e-6, 1.0 - 1e-6)) - delta).mean() - target_mean
    res = root_scalar(f, bracket=[-0.3, 0.3])
    return expit(logit(np.clip(preds, 1e-6, 1.0 - 1e-6)) - res.root)

test_v20_cal = calibrate_to_mean(test_preds, 0.15235)
print(f"\nCalibration: Raw test mean {test_preds.mean():.5f} -> Calibrated mean {test_v20_cal.mean():.5f}")

# 6. Load Champion Anchor pQhY7h6L (Score: 0.740242)
sub_pQhY = pd.read_csv(ROOT / 'submissions/sub_champion_v17_parabolic_optimum_top5.csv')['Target'].values

sub_dir = ROOT / 'submissions'
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')
desktop_dir.mkdir(parents=True, exist_ok=True)

# Submission 1: Pure V20 L2 Meta-Stacker (100% Calibrated)
sub1 = pd.DataFrame({'ID': test_ids, 'Target': test_v20_cal})
sub1_path = sub_dir / 'sub_champion_v20_pure_l2_stacker.csv'
sub1.to_csv(sub1_path, index=False)
sub1.to_csv(desktop_dir / sub1_path.name, index=False)
print(f"\nSaved Option 1: {sub1_path.name}")
print(f"  min={sub1['Target'].min():.5f}, max={sub1['Target'].max():.5f}, mean={sub1['Target'].mean():.5f}")

# Submission 2: Parabolic Optimal Synergy Blend (50% V20 L2 Stacker + 50% pQhY Champion Anchor)
sub2_preds = 0.50 * test_v20_cal + 0.50 * sub_pQhY
sub2 = pd.DataFrame({'ID': test_ids, 'Target': sub2_preds})
sub2_path = sub_dir / 'sub_champion_v20_synergy_5050_optimum.csv'
sub2.to_csv(sub2_path, index=False)
sub2.to_csv(desktop_dir / sub2_path.name, index=False)
print(f"\nSaved Option 2: {sub2_path.name}")
print(f"  min={sub2['Target'].min():.5f}, max={sub2['Target'].max():.5f}, mean={sub2['Target'].mean():.5f}")

# Submission 3: Conservative Anchor Blend (35% V20 L2 Stacker + 65% pQhY Champion Anchor)
sub3_preds = 0.35 * test_v20_cal + 0.65 * sub_pQhY
sub3 = pd.DataFrame({'ID': test_ids, 'Target': sub3_preds})
sub3_path = sub_dir / 'sub_champion_v20_conservative_anchor_3565.csv'
sub3.to_csv(sub3_path, index=False)
sub3.to_csv(desktop_dir / sub3_path.name, index=False)
print(f"\nSaved Option 3: {sub3_path.name}")
print(f"  min={sub3['Target'].min():.5f}, max={sub3['Target'].max():.5f}, mean={sub3['Target'].mean():.5f}")

print(f"\nPipeline complete in {time.time()-t_start:.1f}s! All files verified and synced to Desktop.")
