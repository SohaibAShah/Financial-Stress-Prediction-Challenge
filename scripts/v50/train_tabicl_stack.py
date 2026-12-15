"""TabICL v2 as a stacker: inputs are logits of base-model OOF predictions plus compact block features.
Run with .venv/tabicl/bin/python. 5-fold. Output: oof_v50/{oof,test}_<tag>.npy and runs/v50_<tag>_<time>/record.json"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from importlib.metadata import version
from scipy.special import logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tabicl import TabICLClassifier
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/v49')); sys.path.insert(0, str(ROOT / 'scripts/v50'))
from block_features import block_features  # noqa: E402
from stack_eval import POOL  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True); ap.add_argument('--estimators', type=int, default=4); ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--only', type=int, default=0)
a = ap.parse_args(); T = 'liquidity_stress_next_30d'; CATS = ['gender', 'region', 'smartphone', 'segment', 'earning_pattern']
tr = pd.read_csv(ROOT / 'data/raw/Train.csv'); te = pd.read_csv(ROOT / 'data/raw/Test.csv'); y = tr[T].values
tname = lambda m: str(Path(m).with_name(Path(m).name.replace('oof', 'test', 1)))
L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))


def build(df, files):
    base = pd.DataFrame({f'p{i}': L(np.load(ROOT / f)) for i, f in enumerate(files)})
    return pd.concat([base, df[CATS + ['arpu']], block_features(df).replace([np.inf, -np.inf], np.nan)], axis=1)


X, Xt = build(tr, POOL), build(te, [tname(m) for m in POOL]); oof = np.full(len(y), np.nan); tst = np.zeros(len(te)); t0 = time.time()
print(a, X.shape, flush=True)
for f, (tri, vai) in enumerate(StratifiedKFold(5, shuffle=True, random_state=a.seed).split(X, y)):
    m = TabICLClassifier(n_estimators=a.estimators, batch_size=1, random_state=a.seed + f, offload_mode='auto')
    m.fit(X.iloc[tri], y[tri]); oof[vai] = m.predict_proba(X.iloc[vai])[:, 1]
    print(f'fold {f} ll {log_loss(y[vai], oof[vai]):.5f} auc {roc_auc_score(y[vai], oof[vai]):.5f} ({time.time() - t0:.0f}s)', flush=True)
    if a.only:
        sys.exit()
    tst += m.predict_proba(Xt)[:, 1] / 5
    print(f'fold {f} test done ({time.time() - t0:.0f}s)', flush=True)
    del m; torch.cuda.empty_cache()
ll, auc = log_loss(y, oof), roc_auc_score(y, oof); score = 0.6 * (1 - ll / 0.595) + 0.4 * auc
print(f'ALL: LL {ll:.5f} AUC {auc:.5f} score {score:.5f}', flush=True)
np.save(ROOT / f'oof_v50/oof_{a.tag}.npy', oof); np.save(ROOT / f'oof_v50/test_{a.tag}.npy', tst)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = ROOT / 'runs' / f'v50_{a.tag}_{time.strftime("%Y%m%d_%H%M%S")}'; d.mkdir(parents=True)
(d / 'record.json').write_text(json.dumps({'args': vars(a), 'members': POOL, 'logloss': ll, 'auc': auc, 'score': score, 'seconds': time.time() - t0,
    'tabicl': version('tabicl'), 'torch': torch.__version__, 'script_sha256': sha(__file__), 'inputs_sha256': {m: sha(ROOT / m) for m in POOL},
    'outputs_sha256': {f: sha(ROOT / 'oof_v50' / f'{f}_{a.tag}.npy') for f in ('oof', 'test')}}, indent=1))
