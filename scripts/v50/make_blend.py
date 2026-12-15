"""Blend a public-best anchor submission with the mean of the TabICL models, in logit space, then match the test prior.
  python scripts/v50/make_blend.py --anchor submissions/X.csv --members icl_top25,icl_top40 --weights 0.15,0.25
The held-out gain is measured on OOF: (1-w) * pool linear stack + w * TabICL mean, over 20 customer-grouped half splits."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize, root_scalar
from scipy.special import expit
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/v50'))
from stack_eval import POOL, L, y, score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--anchor', required=True); ap.add_argument('--members', required=True); ap.add_argument('--weights', default='0.15,0.25')
ap.add_argument('--name', default=None, help='output filename stem')
a = ap.parse_args(); groups = [g.split(',') for g in a.members.split('+')]; names = sum(groups, []); weights = [float(w) for w in a.weights.split(',')]
Z = np.stack([L(np.load(ROOT / m)) for m in POOL], 1)
# members are averaged within each '+'-separated family first, so each family gets an equal share
fam = lambda kind: np.mean([np.mean([L(np.load(ROOT / f'oof_v50/{kind}_{m}.npy')) for m in g], 0) for g in groups], 0)
icl, icl_t = fam('oof'), fam('test')
cust = np.repeat(np.arange(10000), 4); rng = np.random.default_rng(0); gains = {w: [] for w in weights}
for _ in range(20):
    A = np.isin(cust, rng.permutation(10000)[:5000]); X, yy = Z[A], y[A]
    def f(v):
        z = v[0] + X @ v[1:]; g = expit(z) - yy
        return np.mean(np.logaddexp(0, z) - yy * z), np.concatenate([[g.mean()], X.T @ g / len(yy)])
    v = minimize(f, np.r_[0, np.full(len(POOL), 1 / len(POOL))], jac=True, method='L-BFGS-B', bounds=[(None, None)] + [(0, None)] * len(POOL)).x
    z = v[0] + Z[~A] @ v[1:]; base = score(y[~A], expit(z))
    for w in weights:
        gains[w].append(score(y[~A], expit((1 - w) * z + w * icl[~A])) - base)
test = pd.read_csv(ROOT / 'data/raw/Test.csv', usecols=['ID']); anchor = pd.read_csv(ROOT / a.anchor)
assert (anchor['ID'].values == test['ID'].values).all()
za = L(anchor['Target'].values); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); outs = {}
for w in weights:
    g = np.array(gains[w]); z = (1 - w) * za + w * icl_t
    p = expit(z - root_scalar(lambda d: expit(z - d).mean() - 0.15235, bracket=[-2, 2]).root)
    assert len(p) == 30000 and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    fn = ROOT / f'submissions/sub_v50_{a.name or f"tabicl{len(names)}"}_w{round(w * 100):02d}.csv'
    pd.DataFrame({'ID': test['ID'], 'Target': p}).to_csv(fn, index=False)
    corr = float(np.corrcoef(p, anchor['Target'])[0, 1]); mad = float(np.abs(p - anchor['Target']).mean())
    print(f'w={w}: holdout gain {g.mean():+.6f} +/- {g.std():.6f} ({(g > 0).sum()}/20) corr vs anchor {corr:.6f} mean abs diff {mad:.5f} -> {fn.name}')
    outs[str(fn.relative_to(ROOT))] = {'weight': w, 'holdout_gain': float(g.mean()), 'holdout_gain_std': float(g.std()), 'corr_vs_anchor': corr, 'sha256': sha(fn)}
d = ROOT / 'runs' / f'v50_blend_{time.strftime("%Y%m%d_%H%M%S")}'; d.mkdir(parents=True)
(d / 'record.json').write_text(json.dumps({'anchor': a.anchor, 'anchor_sha256': sha(ROOT / a.anchor), 'members': groups, 'test_prior': 0.15235, 'outputs': outs,
    'inputs_sha256': {m: sha(ROOT / f'oof_v50/test_{m}.npy') for m in names}, 'script_sha256': sha(__file__)}, indent=1))
