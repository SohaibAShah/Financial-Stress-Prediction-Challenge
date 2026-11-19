import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import minimize, root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_neural = np.load(ROOT / 'oof_v18_grand_neural_meta.npy')
oof_v19 = np.load(ROOT / 'oof_v19_cb_multicat_3seed.npy')
oof_v24_cb = np.load(ROOT / 'oof_v24_te_catboost.npy')
oof_v24_lgb = np.load(ROOT / 'oof_v24_te_lgb.npy')
oof_v24_xgb = np.load(ROOT / 'oof_v24_te_xgb.npy')

test_neural = np.load(ROOT / 'test_v18_grand_neural_meta.npy')
test_v19 = np.load(ROOT / 'test_v19_cb_multicat_3seed.npy')
test_v24_cb = np.load(ROOT / 'test_v24_te_catboost.npy')
test_v24_lgb = np.load(ROOT / 'test_v24_te_lgb.npy')
test_v24_xgb = np.load(ROOT / 'test_v24_te_xgb.npy')

def match_prior(p, target_mean=0.1500):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# 1. Base Champion OOF (3-model)
oof_champ_3m = 0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb
z_champ = logit(np.clip(oof_champ_3m, 1e-6, 1.0 - 1e-6))
p_champ_opt = match_prior(expit(1.05058 * z_champ), 0.1500)
ll_3m = log_loss(y_true, p_champ_opt)
auc_3m = roc_auc_score(y_true, p_champ_opt)
sc_3m = 0.6 * (1.0 - ll_3m / 0.595) + 0.4 * auc_3m
print(f"Base 3-Model Champion OOF: LogLoss={ll_3m:.5f}, AUC={auc_3m:.5f}, Score={sc_3m:.5f}")

# 2. Individual models
model_oofs = [oof_neural, oof_v19, oof_v24_cb, oof_v24_lgb, oof_v24_xgb]
model_tests = [test_neural, test_v19, test_v24_cb, test_v24_lgb, test_v24_xgb]
names = ['Neural', 'V19_CB', 'V24_CB', 'V24_LGB', 'V24_XGB']

print("\nIndividual Models OOF:")
for name, oof in zip(names, model_oofs):
    p = match_prior(oof, 0.1500)
    ll = log_loss(y_true, p)
    auc = roc_auc_score(y_true, p)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"  {name:10s} | LogLoss: {ll:.5f} | AUC: {auc:.5f} | Score: {sc:.5f}")

# 3. Optimize logit blend weights for the Zindi competition objective:
# loss = - Score = - [ 0.6 * (1 - LogLoss / 0.595) + 0.4 * AUC ]
logits = np.column_stack([logit(np.clip(m, 1e-6, 1.0 - 1e-6)) for m in model_oofs])

def objective(w):
    w = np.array(w)
    w = w / np.sum(w)
    z_blend = logits @ w
    p_blend = match_prior(expit(1.05058 * z_blend), 0.1500)
    ll = log_loss(y_true, p_blend)
    auc = roc_auc_score(y_true, p_blend)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    return -sc

w0 = [0.35, 0.35, 0.30, 0.0, 0.0]
bounds = [(0.0, 1.0)] * 5

res = minimize(objective, w0, bounds=bounds, method='Nelder-Mead', options={'maxiter': 2000})
best_w = res.x / np.sum(res.x)

z_opt = logits @ best_w
p_opt = match_prior(expit(1.05058 * z_opt), 0.1500)
ll_opt = log_loss(y_true, p_opt)
auc_opt = roc_auc_score(y_true, p_opt)
sc_opt = 0.6 * (1.0 - ll_opt / 0.595) + 0.4 * auc_opt

print("\n" + "=" * 80)
print(f"OPTIMAL 5-FAMILY ENSEMBLE OOF:")
print(f"  Weights: {dict(zip(names, [round(x, 4) for x in best_w]))}")
print(f"  Log Loss   : {ll_opt:.5f} ({ll_opt - ll_3m:+.5f})")
print(f"  ROC-AUC    : {auc_opt:.5f} ({auc_opt - auc_3m:+.5f})")
print(f"  Zindi Score: {sc_opt:.5f} ({sc_opt - sc_3m:+.5f})")
print("=" * 80)
