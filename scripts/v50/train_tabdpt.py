"""TabDPT (second pretrained tabular model) on the top-N engineered features. Run with .venv/tabdpt/bin/python.
No tuning on the outer fold. Output: oof_v50/{oof,test}_<tag>.npy and runs/v50_<tag>_<time>/record.json"""
import argparse, hashlib, json, sys, time
from importlib.metadata import version
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tabdpt import TabDPTClassifier
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/v49'))
from common import load  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True); ap.add_argument('--top', type=int, default=40); ap.add_argument('--context', type=int, default=8192)
ap.add_argument('--ens', type=int, default=4, help='predictions averaged over different random contexts'); ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--reduction', default='subsample'); ap.add_argument('--normalizer', default='standard'); ap.add_argument('--only', type=int, default=0)
a = ap.parse_args()
A, At, C, Ct, y, ids = load()
cols = pd.read_csv(ROOT / 'oof_v50/lgb_gain_order.csv')['feature'].values[:a.top]
both = pd.concat([C, Ct]); X = A[cols].copy(); Xt = At[cols].copy()
for c in C.columns:
    k = pd.Categorical(both[c]).categories; X[c] = pd.Categorical(C[c], categories=k).codes; Xt[c] = pd.Categorical(Ct[c], categories=k).codes
med = X.median(); X = X.fillna(med).values.astype(np.float32); Xt = Xt.fillna(med).values.astype(np.float32)
oof = np.full(len(y), np.nan); tst = np.zeros(len(Xt)); t0 = time.time(); print(a, X.shape, flush=True)
for f, (tri, vai) in enumerate(StratifiedKFold(5, shuffle=True, random_state=a.seed).split(X, y)):
    m = TabDPTClassifier(normalizer=a.normalizer, context_reduction=a.reduction, compile=False, verbose=False); m.fit(X[tri], y[tri])
    pred = lambda Z: np.mean([m.predict_proba(Z, context_size=a.context, batch_size=256, seed=a.seed * 100 + e)[:, 1] for e in range(a.ens)], 0)
    oof[vai] = pred(X[vai]); print(f'fold {f} ll {log_loss(y[vai], oof[vai]):.5f} auc {roc_auc_score(y[vai], oof[vai]):.5f} ({time.time() - t0:.0f}s)', flush=True)
    if a.only:
        sys.exit()
    tst += pred(Xt) / 5; print(f'fold {f} test done ({time.time() - t0:.0f}s)', flush=True)
ll, auc = log_loss(y, oof), roc_auc_score(y, oof); score = 0.6 * (1 - ll / 0.595) + 0.4 * auc
print(f'ALL: LL {ll:.5f} AUC {auc:.5f} score {score:.5f}', flush=True)
np.save(ROOT / f'oof_v50/oof_{a.tag}.npy', oof); np.save(ROOT / f'oof_v50/test_{a.tag}.npy', tst)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = ROOT / 'runs' / f'v50_{a.tag}_{time.strftime("%Y%m%d_%H%M%S")}'; d.mkdir(parents=True)
(d / 'record.json').write_text(json.dumps({'args': vars(a), 'logloss': ll, 'auc': auc, 'score': score, 'seconds': time.time() - t0, 'tabdpt': version('tabdpt'),
    'torch': torch.__version__, 'script_sha256': sha(__file__), 'feature_order_sha256': sha(ROOT / 'oof_v50/lgb_gain_order.csv'),
    'data_sha256': {f: sha(ROOT / 'data/raw' / f) for f in ('Train.csv', 'Test.csv')},
    'outputs_sha256': {f: sha(ROOT / 'oof_v50' / f'{f}_{a.tag}.npy') for f in ('oof', 'test')}}, indent=1))
