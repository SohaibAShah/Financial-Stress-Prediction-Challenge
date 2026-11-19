import glob
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

# Load targets
df = pd.read_csv(ROOT / 'data/raw/Train.csv', usecols=['liquidity_stress_next_30d'])
y = df['liquidity_stress_next_30d'].values
test = pd.read_csv(ROOT / 'data/raw/Test.csv', usecols=['ID'])
test_ids = test['ID'].values

def comp_score(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    ll = log_loss(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    return score, ll, auc

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

model_names = [
    'v18_grand_neural_meta',
    'v24_te_catboost',
    'v19_cb_multicat_3seed',
    'v34_cb6',
    'v34_cb5',
    'v33_cb_shocks',
    'v27_cust_panel_cb',
    'v18_cb_d7',
    'v21_cb_temporal',
    'v24_te_xgb',
    'v24_te_lgb',
    'v34_xgb',
    'v18_xgb_gpu',
    'v29_xgb_shocks',
    'v34_lgb'
]

X_oof = []
X_test = []
valid_names = []
for name in model_names:
    oof_file = ROOT / f"oof_{name}.npy"
    test_file = ROOT / f"test_{name}.npy"
    if oof_file.is_file() and test_file.is_file():
        X_oof.append(np.load(oof_file))
        X_test.append(np.load(test_file))
        valid_names.append(name)

X_oof = np.column_stack(X_oof)
X_test = np.column_stack(X_test)
print(f"Loaded {len(valid_names)} model pairs (OOF & Test).")

# Transform to logits
Z_oof = logit(np.clip(X_oof, 1e-5, 1.0 - 1e-5))
Z_test = logit(np.clip(X_test, 1e-5, 1.0 - 1e-5))

# Fit L2 Regularized Logistic Regression on Logits
clf = LogisticRegression(C=0.1, solver='lbfgs', max_iter=1000)
clf.fit(Z_oof, y)

print("\nModel Coefficients in Logit Stacker:")
for name, coef in zip(valid_names, clf.coef_[0]):
    print(f"  {name:30s}: {coef:+7.4f}")
print(f"  {'Intercept':30s}: {clf.intercept_[0]:+7.4f}")

oof_pred = clf.predict_proba(Z_oof)[:, 1]
s, ll, auc = comp_score(y, oof_pred)
print(f"\nOOF Score: {s:.5f} | LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f}")

# Generate test predictions
test_pred_raw = clf.predict_proba(Z_test)[:, 1]
test_pred_cal = match_prior(test_pred_raw, 0.15235)

print(f"\nTest Raw Mean: {test_pred_raw.mean():.5f}, Calibrated Mean: {test_pred_cal.mean():.5f}")
print(f"Test Min: {test_pred_cal.min():.6f}, Max: {test_pred_cal.max():.6f}")

# Check correlation with our all-time best submission XtV4VAP8
p_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values
corr = np.corrcoef(test_pred_cal, p_pb)[0, 1]
print(f"Correlation with PB (XtV4VAP8): {corr:.6f}")

# Save the pure 15-model Logit Stacker
out_name = 'sub_apex_v35_grand_logit_stacker_calibrated.csv'
sub = pd.DataFrame({'ID': test_ids, 'Target': test_pred_cal})
sub.to_csv(ROOT / 'submissions' / out_name, index=False)
sub.to_csv(desktop_dir / out_name, index=False)
print(f"Saved to: {ROOT / 'submissions' / out_name}")
print(f"Exported to: {desktop_dir / out_name}")

# Now evaluate synergy blends between XtV4VAP8 (PB = 0.740325) and Logit Stacker
# Let's test blend weights: 90/10, 85/15, 80/20, 70/30 in logit space
z_pb = logit(np.clip(p_pb, 1e-6, 1.0 - 1e-6))
z_stack = logit(np.clip(test_pred_cal, 1e-6, 1.0 - 1e-6))

for w in [0.95, 0.90, 0.85, 0.80]:
    z_blend = w * z_pb + (1.0 - w) * z_stack
    p_blend = match_prior(expit(z_blend), 0.15235)
    blend_name = f'sub_apex_v35_pb_synergy_w{int(w*100)}_{int((1-w)*100)}.csv'
    sub_blend = pd.DataFrame({'ID': test_ids, 'Target': p_blend})
    sub_blend.to_csv(ROOT / 'submissions' / blend_name, index=False)
    sub_blend.to_csv(desktop_dir / blend_name, index=False)
    print(f"Generated {blend_name} (Corr vs PB: {np.corrcoef(p_blend, p_pb)[0, 1]:.6f})")
