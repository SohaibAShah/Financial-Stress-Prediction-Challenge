"""Non-negative logit stack. Evaluate on 20 customer-grouped 50/50 splits against the champion recipe.
p = sigmoid(b + sum_i w_i * logit(p_i)), w_i >= 0. Usage: python stack_nonneg.py [--write]"""
import sys, json, hashlib, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import minimize, root_scalar
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
y = pd.read_csv(ROOT / 'data/raw/Train.csv', usecols=['liquidity_stress_next_30d']).values.ravel()
L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
tpath = lambda o: Path(o).with_name(Path(o).name.replace('oof', 'test', 1))
score = lambda yy, p: 0.6 * (1 - log_loss(yy, p) / 0.595) + 0.4 * roc_auc_score(yy, p)
CHAMP = ['oof_v18_grand_neural_meta.npy', 'oof_v19_cb_multicat_3seed.npy', 'oof_v24_te_catboost.npy']
POOL = CHAMP + ['oof_v38_grand_neural_meta.npy', 'oof_v45_grand_trajectory_meta.npy', 'oof_v12/oof_cb_d5.npy', 'oof_v34_cb6.npy', 'oof_v47_cb_trajectory.npy', 'oof_v12/oof_xgb.npy']
NEW = sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'oof_v49').glob('oof_*.npy'))

def fit_nn(Z, yy):
    k = Z.shape[1]
    def f(v):
        z = v[0] + Z @ v[1:]; g = expit(z) - yy
        return np.mean(np.logaddexp(0, z) - yy * z), np.concatenate([[g.mean()], Z.T @ g / len(yy)])
    return minimize(f, np.concatenate([[0], np.full(k, 1 / k)]), jac=True, method='L-BFGS-B', bounds=[(None, None)] + [(0, None)] * k).x

def evaluate(names, n=20):
    Z = np.stack([L(np.load(ROOT / m)) for m in names], 1); cust = np.repeat(np.arange(10000), 4); rng = np.random.default_rng(0); out = []
    for _ in range(n):
        A = np.isin(cust, rng.permutation(10000)[:5000]); v = fit_nn(Z[A], y[A]); out.append(score(y[~A], expit(v[0] + Z[~A] @ v[1:])))
    return np.array(out), fit_nn(Z, y)

base, _ = evaluate(CHAMP); print(f'champion recipe (refit nonneg): {base.mean():.6f}')
for nm in NEW:
    o = np.load(ROOT / nm); print(f'{nm}: alone LL {log_loss(y, o):.5f} AUC {roc_auc_score(y, o):.5f} score {score(y, o):.5f}')
sets = {'champ_new': CHAMP + NEW, 'pool_new': POOL + NEW}
res = {}
for k, names in sets.items():
    s, v = evaluate(names); d = s - base; res[k] = (d.mean(), d.std(), names, v)
    print(f'{k:10s} {s.mean():.6f} gain {d.mean():+.6f} +/- {d.std():.6f}  weights', {Path(x).name: round(float(w), 3) for x, w in zip(names, v[1:])})
if '--write' in sys.argv:
    k = max(res, key=lambda r: res[r][0]); gain, sd, names, v = res[k]
    ids = pd.read_csv(ROOT / 'data/raw/Test.csv', usecols=['ID'])['ID'].values
    zt = v[0] + np.stack([L(np.load(ROOT / tpath(m))) for m in names], 1) @ v[1:]
    p = expit(zt - root_scalar(lambda d: expit(zt - d).mean() - 0.15235, bracket=[-2, 2]).root)
    champ = pd.read_csv(ROOT / 'submissions/sub_apex_v46_pure_champion_trinity.csv')['Target'].values
    fn = ROOT / f'submissions/sub_v49_nonneg_stack_{k}.csv'; pd.DataFrame({'ID': ids, 'Target': p}).to_csv(fn, index=False)
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    d = ROOT / 'runs' / f'v49_stack_{k}_{time.strftime("%Y%m%d_%H%M%S")}'; d.mkdir(parents=True)
    (d / 'record.json').write_text(json.dumps({'set': k, 'members': names, 'intercept': float(v[0]), 'weights': v[1:].tolist(), 'test_prior': 0.15235,
        'holdout_20_customer_splits': {'champion_recipe': float(base.mean()), 'gain': float(gain), 'gain_std': float(sd)},
        'output': {str(fn.relative_to(ROOT)): sha(fn)}, 'inputs_sha256': {m: sha(ROOT / m) for m in names},
        'script_sha256': sha(__file__)}, indent=1))
    print('wrote', fn, 'corr vs champion', round(float(np.corrcoef(p, champ)[0, 1]), 5), '| record', d)
