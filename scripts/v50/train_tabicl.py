"""TabICL v2 (pretrained tabular foundation model, in-context; open weights) out-of-fold predictions.
Run with .venv/tabicl/bin/python. No early stopping or tuning, so every fold prediction is out-of-sample.
Output: oof_v50/{oof,test}_<tag>.npy and runs/v50_<tag>_<time>/record.json
  --features raw (original columns) | block (compact block features + demographics) | both"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from importlib.metadata import version
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tabicl import TabICLClassifier
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/v49'))
from block_features import block_features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True); ap.add_argument('--features', choices=['raw', 'block', 'both', 'top'], default='both')
ap.add_argument('--folds', type=int, default=5); ap.add_argument('--only', type=int, default=0, help='run only the first N folds (probe)')
ap.add_argument('--finetune', type=int, default=0, help='fine-tune the pretrained weights for up to N epochs (0 = off)')
ap.add_argument('--ft_lr', type=float, default=1e-5); ap.add_argument('--chunk', type=int, default=3000)
ap.add_argument('--top', type=int, default=120); ap.add_argument('--estimators', type=int, default=4); ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args(); T = 'liquidity_stress_next_30d'; CATS = ['gender', 'region', 'smartphone', 'segment', 'earning_pattern']
tr = pd.read_csv(ROOT / 'data/raw/Train.csv'); te = pd.read_csv(ROOT / 'data/raw/Test.csv'); y = tr[T].values


def build(df):
    raw = df.drop(columns=[c for c in ('ID', T) if c in df])
    blk = block_features(df).replace([np.inf, -np.inf], np.nan)
    if a.features == 'raw':
        return raw
    if a.features == 'block':
        return pd.concat([raw[CATS + ['arpu']], blk], axis=1)
    return pd.concat([raw, blk.drop(columns=['age'])], axis=1)


if a.features == 'top':
    # engineered top249 + block features, cut to the most important by a quick LightGBM (importance uses all train labels)
    import lightgbm as lgb
    from common import load
    A, At, C, Ct, _, _ = load()
    cache = ROOT / 'oof_v50/lgb_gain_order.csv'
    if not cache.exists():
        imp = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, colsample_bytree=0.5, verbose=-1, n_jobs=2, random_state=0).fit(A, y)
        cache.parent.mkdir(exist_ok=True)
        pd.Series(A.columns[np.argsort(imp.booster_.feature_importance('gain'))[::-1]], name='feature').to_csv(cache, index=False)
    cols = pd.read_csv(cache)['feature'].values[:a.top]
    X, Xt = pd.concat([A[cols], C], axis=1), pd.concat([At[cols], Ct], axis=1)
else:
    X, Xt = build(tr), build(te)
oof = np.full(len(y), np.nan); tst = np.zeros(len(te)); t0 = time.time()
print(a, X.shape, flush=True)
splits = list(StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(X, y))
for f, (tri, vai) in enumerate(splits[:a.only or a.folds]):
    if a.finetune:
        # epochs are chosen on an automatic 10% slice of the training fold, so the outer fold stays out-of-sample
        from tabicl import FinetunedTabICLClassifier
        m = FinetunedTabICLClassifier(epochs=a.finetune, learning_rate=a.ft_lr, max_data_size=a.chunk, patience=5, eval_metric='log_loss',
                                      n_estimators_inference=a.estimators, n_estimators_finetune=1, n_estimators_validation=1, random_state=a.seed + f, verbose=True,
                                      extra_classifier_kwargs={'batch_size': 1, 'offload_mode': 'auto'})
    else:
        m = TabICLClassifier(n_estimators=a.estimators, batch_size=1, random_state=a.seed + f, offload_mode='auto')
    m.fit(X.iloc[tri], y[tri]); oof[vai] = m.predict_proba(X.iloc[vai])[:, 1]
    print(f'fold {f} ll {log_loss(y[vai], oof[vai]):.5f} auc {roc_auc_score(y[vai], oof[vai]):.5f} ({time.time() - t0:.0f}s)', flush=True)
    if not a.only:
        tst += m.predict_proba(Xt)[:, 1] / a.folds
        print(f'fold {f} test done ({time.time() - t0:.0f}s) peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    del m; torch.cuda.empty_cache()
if a.only:
    sys.exit()
ll, auc = log_loss(y, oof), roc_auc_score(y, oof); score = 0.6 * (1 - ll / 0.595) + 0.4 * auc
print(f'ALL: LL {ll:.5f} AUC {auc:.5f} score {score:.5f}', flush=True)
(ROOT / 'oof_v50').mkdir(exist_ok=True)
np.save(ROOT / f'oof_v50/oof_{a.tag}.npy', oof); np.save(ROOT / f'oof_v50/test_{a.tag}.npy', tst)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = ROOT / 'runs' / f'v50_{a.tag}_{time.strftime("%Y%m%d_%H%M%S")}'; d.mkdir(parents=True)
(d / 'record.json').write_text(json.dumps({'args': vars(a), 'n_features': X.shape[1], 'logloss': ll, 'auc': auc, 'score': score, 'seconds': time.time() - t0,
    'tabicl': version('tabicl'), 'torch': torch.__version__, 'script_sha256': sha(__file__),
    'data_sha256': {f: sha(ROOT / 'data/raw' / f) for f in ('Train.csv', 'Test.csv')},
    'outputs_sha256': {f: sha(ROOT / 'oof_v50' / f'{f}_{a.tag}.npy') for f in ('oof', 'test')}}, indent=1))
