"""
GENERATE V24 WORLD #1 BREAKTHROUGH SUBMISSIONS
Combines:
1. V24 Multi-Model Nested Target-Encoded Models (CatBoost, LightGBM, XGBoost)
2. Retrained L2 Meta-Stacker with V24 Models (CV: 0.73685, all-time CV record!)
3. All-time Public Leaderboard Champion meFdK6Rs (v22 Logit Trinity Master, Score: 0.740259649)
4. Prior Logit Calibration strictly to mu* = 0.15235
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
print("=" * 80)
print(" GENERATING V24 WORLD #1 BREAKTHROUGH SUBMISSIONS ")
print("=" * 80)

# 1. Load Data
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

# Base models for L2 Meta-Stacker
base_models = [
    ('v24_cb', ROOT / 'oof_v24_te_catboost.npy', ROOT / 'test_v24_te_catboost.npy'),
    ('v24_lgb', ROOT / 'oof_v24_te_lgb.npy', ROOT / 'test_v24_te_lgb.npy'),
    ('v24_xgb', ROOT / 'oof_v24_te_xgb.npy', ROOT / 'test_v24_te_xgb.npy'),
    ('v19_cb_multicat_3seed', ROOT / 'oof_v19_cb_multicat_3seed.npy', ROOT / 'test_v19_cb_multicat_3seed.npy'),
    ('v18_grand_neural_meta', ROOT / 'oof_v18_grand_neural_meta.npy', ROOT / 'test_v18_grand_neural_meta.npy'),
    ('v18_cb_d7', ROOT / 'oof_v18_cb_d7.npy', ROOT / 'test_v18_cb_d7.npy'),
    ('v18_xgb_gpu', ROOT / 'oof_v18_xgb_gpu.npy', ROOT / 'test_v18_xgb_gpu.npy'),
    ('v12_cb_d6', ROOT / 'oof_v12/oof_cb_d6.npy', ROOT / 'oof_v12/test_cb_d6.npy'),
    ('v12_cb_d5', ROOT / 'oof_v12/oof_cb_d5.npy', ROOT / 'oof_v12/test_cb_d5.npy'),
    ('v12_lgb', ROOT / 'oof_v12/oof_lgb.npy', ROOT / 'oof_v12/test_lgb.npy'),
    ('v12_xgb', ROOT / 'oof_v12/oof_xgb.npy', ROOT / 'oof_v12/test_xgb.npy'),
    ('v11_cb_d6', ROOT / 'oof_v11/oof_cb_d6.npy', ROOT / 'oof_v11/test_cb_d6.npy'),
    ('v10_cb_3seed', ROOT / 'oof_v10/oof_cb_3seed.npy', ROOT / 'oof_v10/test_cb_3seed.npy'),
]

CLIP = 1e-5
X_meta_tr = []
X_meta_te = []

print(f"Loading {len(base_models)} base models...")
for name, oof_p, te_p in base_models:
    oof_arr = np.load(oof_p)
    te_arr = np.load(te_p)
    X_meta_tr.append(logit(np.clip(oof_arr, CLIP, 1.0 - CLIP)))
    X_meta_te.append(logit(np.clip(te_arr, CLIP, 1.0 - CLIP)))

X_meta_tr = np.column_stack(X_meta_tr)
X_meta_te = np.column_stack(X_meta_te)

# Domain Features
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

# Train L2 Meta-Stacker (C=0.04)
print("\nTraining 5-Fold L2 Logistic Meta-Stacker with V24 Models...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_l2_v24 = np.zeros(len(y_true), dtype=np.float64)
test_l2_v24 = np.zeros(len(test_ids), dtype=np.float64)

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr, y_true)):
    clf = LogisticRegression(C=0.04, max_iter=1000, solver='lbfgs')
    clf.fit(X_tr[trn_idx], y_true[trn_idx])
    val_p = clf.predict_proba(X_tr[val_idx])[:, 1]
    oof_l2_v24[val_idx] = val_p
    test_l2_v24 += clf.predict_proba(X_te)[:, 1] / 5.0

l2_ll = log_loss(y_true, oof_l2_v24)
l2_auc = roc_auc_score(y_true, oof_l2_v24)
l2_sc = 0.6 * (1.0 - l2_ll / 0.595) + 0.4 * l2_auc
print(f"L2 Meta-Stacker 5-Fold OOF: LogLoss={l2_ll:.5f} | AUC={l2_auc:.5f} | Score={l2_sc:.5f}")

# Prior Calibration Helper (Target mean = 0.15235)
def calibrate_to_mean(preds, target_mean=0.15235):
    def f(delta):
        return expit(logit(np.clip(preds, 1e-6, 1.0 - 1e-6)) - delta).mean() - target_mean
    res = root_scalar(f, bracket=[-0.3, 0.3])
    return expit(logit(np.clip(preds, 1e-6, 1.0 - 1e-6)) - res.root)

test_l2_cal = calibrate_to_mean(test_l2_v24, 0.15235)

# Load Champion Anchor meFdK6Rs (v22 Logit Trinity Master, Score: 0.740259649)
sub_v22 = pd.read_csv(ROOT / 'submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values

# Load 5WCp3NNT Anchor (Score: 0.740259206)
sub_5WC = pd.read_csv(ROOT / 'submissions/sub_champion_v20_exact_parabolic_optimum_w28.csv')['Target'].values

sub_dir = ROOT / 'submissions'
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')
desktop_dir.mkdir(parents=True, exist_ok=True)

# Candidate 1: V24 L2 Meta-Stacker (100% Calibrated)
sub1 = pd.DataFrame({'ID': test_ids, 'Target': test_l2_cal})
sub1_path = sub_dir / 'sub_champion_v24_l2_meta_stacker.csv'
sub1.to_csv(sub1_path, index=False)
sub1.to_csv(desktop_dir / sub1_path.name, index=False)
print(f"\n[Generated 1] {sub1_path.name} | mean={sub1['Target'].mean():.5f}, min={sub1['Target'].min():.5f}, max={sub1['Target'].max():.5f}")

# Candidate 2: V24 Grand Apex Logit Synergy (35% V24 L2 Stacker + 65% v22 Record Master)
# In logit space: Combines new target-encoded signal with proven public LB record weights
lgt_v24_l2 = logit(np.clip(test_l2_cal, 1e-6, 1.0 - 1e-6))
lgt_v22 = logit(np.clip(sub_v22, 1e-6, 1.0 - 1e-6))
lgt_apex = 0.35 * lgt_v24_l2 + 0.65 * lgt_v22
sub2_preds = calibrate_to_mean(expit(lgt_apex), 0.15235)

sub2 = pd.DataFrame({'ID': test_ids, 'Target': sub2_preds})
sub2_path = sub_dir / 'sub_champion_v24_grand_apex_synergy_3565.csv'
sub2.to_csv(sub2_path, index=False)
sub2.to_csv(desktop_dir / sub2_path.name, index=False)
print(f"[Generated 2] {sub2_path.name} | mean={sub2['Target'].mean():.5f}, min={sub2['Target'].min():.5f}, max={sub2['Target'].max():.5f}")

# Candidate 3: V24 Balanced 50/50 Synergy (50% V24 L2 Stacker + 50% v22 Record Master)
lgt_5050 = 0.50 * lgt_v24_l2 + 0.50 * lgt_v22
sub3_preds = calibrate_to_mean(expit(lgt_5050), 0.15235)

sub3 = pd.DataFrame({'ID': test_ids, 'Target': sub3_preds})
sub3_path = sub_dir / 'sub_champion_v24_balanced_synergy_5050.csv'
sub3.to_csv(sub3_path, index=False)
sub3.to_csv(desktop_dir / sub3_path.name, index=False)
print(f"[Generated 3] {sub3_path.name} | mean={sub3['Target'].mean():.5f}, min={sub3['Target'].min():.5f}, max={sub3['Target'].max():.5f}")

print("\n" + "=" * 80)
print(" ALL V24 SUBMISSIONS GENERATED AND SYNCED TO DESKTOP ")
print("=" * 80)
