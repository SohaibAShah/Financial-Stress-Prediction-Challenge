"""Does a new model add anything to the non-negative logit stack? Same 20 customer-grouped 50/50 splits as v49.
  python scripts/v50/stack_eval.py oof_v50/oof_x.npy [more.npy ...]"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
y = pd.read_csv(ROOT / 'data/raw/Train.csv', usecols=['liquidity_stress_next_30d']).values.ravel()
L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
score = lambda yy, p: 0.6 * (1 - log_loss(yy, p) / 0.595) + 0.4 * roc_auc_score(yy, p)
POOL = ['oof_v18_grand_neural_meta.npy', 'oof_v19_cb_multicat_3seed.npy', 'oof_v24_te_catboost.npy', 'oof_v38_grand_neural_meta.npy',
        'oof_v45_grand_trajectory_meta.npy', 'oof_v12/oof_cb_d5.npy', 'oof_v34_cb6.npy', 'oof_v47_cb_trajectory.npy', 'oof_v12/oof_xgb.npy']


def evaluate(names, n=20):
    Z = np.stack([L(np.load(ROOT / m)) for m in names], 1); cust = np.repeat(np.arange(10000), 4); rng = np.random.default_rng(0); out, ws = [], []
    for _ in range(n):
        A = np.isin(cust, rng.permutation(10000)[:5000]); X, yy = Z[A], y[A]; k = Z.shape[1]
        def f(v):
            z = v[0] + X @ v[1:]; g = expit(z) - yy
            return np.mean(np.logaddexp(0, z) - yy * z), np.concatenate([[g.mean()], X.T @ g / len(yy)])
        v = minimize(f, np.concatenate([[0], np.full(k, 1 / k)]), jac=True, method='L-BFGS-B', bounds=[(None, None)] + [(0, None)] * k).x
        out.append(score(y[~A], expit(v[0] + Z[~A] @ v[1:]))); ws.append(v[1:])
    return np.array(out), np.mean(ws, 0)


if __name__ == '__main__':
    base, _ = evaluate(POOL); print(f'pool alone: {base.mean():.6f}')
    new = sys.argv[1:]
    for group in [[m] for m in new] + ([new] if len(new) > 1 else []):
        for m in group if len(group) == 1 else []:
            o = np.load(ROOT / m); print(f'{m}: alone LL {log_loss(y, o):.5f} AUC {roc_auc_score(y, o):.5f}')
        s, w = evaluate(POOL + group); d = s - base
        print(f'  pool + {[Path(g).name for g in group]}: gain {d.mean():+.6f} +/- {d.std():.6f}, positive in {(d > 0).sum()}/20, new weights {np.round(w[len(POOL):], 3)}', flush=True)
