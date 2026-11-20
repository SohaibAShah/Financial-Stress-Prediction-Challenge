import glob
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import minimize, root_scalar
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

# Load the top distinct architecture models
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
N = X_oof.shape[1]

# Non-Negative Logit Blending
# z_ens = sum(w_i * z_i) where w_i >= 0, sum(w_i) = 1
Z_oof = logit(np.clip(X_oof, 1e-5, 1.0 - 1e-5))
Z_test = logit(np.clip(X_test, 1e-5, 1.0 - 1e-5))

def loss_func(w):
    w = np.maximum(w, 0)
    w = w / np.sum(w)
    z_blend = Z_oof @ w
    p_blend = expit(z_blend)
    # optimize log loss
    return log_loss(y, p_blend)

w0 = np.ones(N) / N
bounds = [(0, 1) for _ in range(N)]
res = minimize(loss_func, w0, method='SLSQP', bounds=bounds, constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})

opt_w = np.maximum(res.x, 0)
opt_w = opt_w / np.sum(opt_w)

z_opt_oof = Z_oof @ opt_w
p_opt_oof = expit(z_opt_oof)

s_raw, ll_raw, auc_raw = comp_score(y, p_opt_oof)
print(f"Non-Negative Logit Stacker (Raw): Score={s_raw:.5f} | LogLoss={ll_raw:.5f} | AUC={auc_raw:.5f}")

print("\nModel Weights in Non-Negative Logit Stacker:")
for name, w in zip(valid_names, opt_w):
    if w > 0.005:
        print(f"  {name:30s}: {w*100:5.2f}%")

# Post-calibration: slope s and intercept b
def calib_obj(params):
    s, b = params
    p = expit(s * z_opt_oof + b)
    score, _, _ = comp_score(y, p)
    return -score

r_cal = minimize(calib_obj, [1.0, 0.0], method='Nelder-Mead')
s_opt_val, b_opt_val = r_cal.x
p_cal_oof = expit(s_opt_val * z_opt_oof + b_opt_val)
s_cal, ll_cal, auc_cal = comp_score(y, p_cal_oof)
print(f"\nCalibrated Non-Negative Logit Stacker: Score={s_cal:.5f} | LogLoss={ll_cal:.5f} | AUC={auc_cal:.5f}")
print(f"Optimal Calibration: slope={s_opt_val:.4f}, bias={b_opt_val:.4f}")

# Compute Test Predictions
z_opt_test = Z_test @ opt_w
p_test_cal = expit(s_opt_val * z_opt_test + b_opt_val)
p_test_cal = match_prior(p_test_cal, 0.15235)

# Check correlation with PB (XtV4VAP8)
p_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values
print(f"Correlation with PB: {np.corrcoef(p_test_cal, p_pb)[0, 1]:.6f}")

# Save the pure calibrated non-negative stacker
out_name = 'sub_apex_v36_non_negative_logit_stacker.csv'
sub = pd.DataFrame({'ID': test_ids, 'Target': p_test_cal})
sub.to_csv(ROOT / 'submissions' / out_name, index=False)
sub.to_csv(desktop_dir / out_name, index=False)
print(f"Saved: {ROOT / 'submissions' / out_name}")
print(f"Exported: {desktop_dir / out_name}")

# Also generate the optimal conservative synergy blends:
z_pb = logit(np.clip(p_pb, 1e-6, 1.0 - 1e-6))
z_v36 = logit(np.clip(p_test_cal, 1e-6, 1.0 - 1e-6))

for w in [0.95, 0.90, 0.85]:
    z_blend = w * z_pb + (1.0 - w) * z_v36
    p_blend = match_prior(expit(z_blend), 0.15235)
    blend_name = f'sub_apex_v36_synergy_w{int(w*100)}_{int((1-w)*100)}.csv'
    sub_b = pd.DataFrame({'ID': test_ids, 'Target': p_blend})
    sub_b.to_csv(ROOT / 'submissions' / blend_name, index=False)
    sub_b.to_csv(desktop_dir / blend_name, index=False)
    print(f"Generated {blend_name} (Corr vs PB: {np.corrcoef(p_blend, p_pb)[0, 1]:.6f})")
