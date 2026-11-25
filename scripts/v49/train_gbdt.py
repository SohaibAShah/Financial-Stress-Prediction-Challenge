"""V49 GBDTs on top249 + block features. 5-fold x 3 seeds, honest early stopping on an inner 10% slice.
  python train_gbdt.py --model cb|xgb|lgb --tag NAME [--depth D] [--lr LR]"""
import argparse, time, json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import log_loss, roc_auc_score
from common import load, ROOT
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--tag', required=True)
ap.add_argument('--depth', type=int, default=6); ap.add_argument('--lr', type=float, default=0.03); ap.add_argument('--seeds', default='42,2024,777'); a = ap.parse_args()
X, Xt, C, Ct, y, ids = load(); cats = list(C.columns)
if a.model == 'cb':
    from catboost import CatBoostClassifier, Pool
    X, Xt = pd.concat([X, C], axis=1), pd.concat([Xt, Ct], axis=1)
    def fit(fi, ei, seed):
        m = CatBoostClassifier(iterations=20000, learning_rate=a.lr, depth=a.depth, l2_leaf_reg=5, border_count=254, task_type='GPU',
                               od_type='Iter', od_wait=400, verbose=0, random_seed=seed)
        m.fit(Pool(X.iloc[fi], y[fi], cat_features=cats), eval_set=Pool(X.iloc[ei], y[ei], cat_features=cats), use_best_model=True)
        return (lambda Z: m.predict_proba(Pool(Z, cat_features=cats))[:, 1]), m.best_iteration_
else:
    for c in cats:
        k = pd.Categorical(pd.concat([C[c], Ct[c]])).categories; X[c] = pd.Categorical(C[c], categories=k); Xt[c] = pd.Categorical(Ct[c], categories=k)
    if a.model == 'xgb':
        import xgboost as xgb
        def fit(fi, ei, seed):
            m = xgb.XGBClassifier(n_estimators=20000, learning_rate=a.lr, max_depth=a.depth, min_child_weight=5, subsample=0.8, colsample_bytree=0.5,
                                  reg_lambda=5, tree_method='hist', device='cuda', enable_categorical=True, early_stopping_rounds=400, eval_metric='logloss', random_state=seed)
            m.fit(X.iloc[fi], y[fi], eval_set=[(X.iloc[ei], y[ei])], verbose=False)
            return (lambda Z: m.predict_proba(Z)[:, 1]), m.best_iteration
    else:
        import lightgbm as lgb
        def fit(fi, ei, seed):
            m = lgb.LGBMClassifier(n_estimators=20000, learning_rate=a.lr, num_leaves=2 ** a.depth - 1, max_depth=a.depth, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.5, reg_lambda=5, verbose=-1, n_jobs=3, random_state=seed)
            m.fit(X.iloc[fi], y[fi], eval_set=[(X.iloc[ei], y[ei])], callbacks=[lgb.early_stopping(400, verbose=False)])
            return (lambda Z: m.predict_proba(Z)[:, 1]), m.best_iteration_
print(a, X.shape, flush=True)
oofs, tests, t0 = [], [], time.time()
for s in [int(v) for v in a.seeds.split(',')]:
    oof = np.zeros(len(y)); tst = np.zeros(len(Xt))
    for f, (tr_i, va_i) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)):
        fi, ei = train_test_split(tr_i, test_size=0.1, stratify=y[tr_i], random_state=s + f)
        pr, it = fit(fi, ei, s + f); oof[va_i] = pr(X.iloc[va_i]); tst += pr(Xt) / 5
        print(f'seed {s} fold {f} it {it} ll {log_loss(y[va_i], oof[va_i]):.5f} ({time.time()-t0:.0f}s)', flush=True)
    print(f'seed {s}: LL {log_loss(y, oof):.5f} AUC {roc_auc_score(y, oof):.5f}', flush=True); oofs.append(oof); tests.append(tst)
o, t = np.mean(oofs, 0), np.mean(tests, 0); ll, auc = log_loss(y, o), roc_auc_score(y, o)
print(f'AVG: LL {ll:.5f} AUC {auc:.5f} score {0.6*(1-ll/0.595)+0.4*auc:.5f}', flush=True)
np.save(ROOT / f'oof_v49/oof_{a.tag}.npy', o); np.save(ROOT / f'oof_v49/test_{a.tag}.npy', t)
(ROOT / f'oof_v49/{a.tag}.json').write_text(json.dumps({'args': vars(a), 'n_features': X.shape[1], 'logloss': ll, 'auc': auc, 'seconds': time.time() - t0}))
