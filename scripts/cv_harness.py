"""Repeated stratified K-fold harness with honest early stopping, cross-fitted calibration and a provenance record per run.

  .venv/bin/python scripts/cv_harness.py --name lgb_eng_v1 --features engineered --repeats 3 --folds 5

Honest early stopping: inside each outer training fold a stratified 10% slice is held out to choose the number of trees; the outer
validation fold is never used for any choice, so the OOF numbers carry no selection optimism. Each repeat uses a different fold split;
the reported mean +/- std is over repeats (noise estimate). Calibration (logit-scale Platt) is cross-fitted on the repeat-averaged OOF.
Output: runs/<name>_<timestamp>/{record.json, oof.npy, test.npy}  (test = mean over all fold models).
The 'proxy' score below is NOT the leaderboard formula: Zindi's log-loss normalisation is undocumented. It is only a reminder of the
60/40 weights (0.6 * (1 - logloss / 0.595) + 0.4 * AUC, where 0.595 is the starter notebook's log loss on its own split)."""
import argparse, hashlib, json, platform, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import prepare_datasets  # noqa: E402

T = "liquidity_stress_next_30d"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc


def git_state():
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts/cv_harness.py"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return c, bool(d)
    except Exception:
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--features", choices=["raw", "engineered", "v2"], default="engineered")
    ap.add_argument("--repeats", type=int, default=3); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31); ap.add_argument("--n_jobs", type=int, default=3)
    ap.add_argument("--min_child_samples", type=int, default=30)
    ap.add_argument("--colsample", type=float, default=0.7)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--reg_alpha", type=float, default=0.0)
    ap.add_argument("--reg_lambda", type=float, default=0.0)
    ap.add_argument("--early_stopping", type=int, default=100)
    a = ap.parse_args()
    train = pd.read_csv(ROOT / "data/raw/Train.csv"); test = pd.read_csv(ROOT / "data/raw/Test.csv"); y = train[T].values
    if a.features == "engineered":
        ftr, fte, cats = prepare_datasets(train, test)
        cols = [c for c in ftr.columns if c not in ("ID", T)]
        X, Xt = ftr[cols], fte[cols]
    else:
        cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
        if a.features == "v2":
            from src.features_v2 import create_features_v2
            tr2, te2 = create_features_v2(train), create_features_v2(test)
        else:
            tr2, te2 = train, test
        cols = [c for c in tr2.columns if c not in ("ID", T)]
        X, Xt = tr2[cols].copy(), te2[cols].copy()
        for c in cats:
            cat = pd.Categorical(pd.concat([train[c], test[c]])).categories
            X[c] = pd.Categorical(X[c], categories=cat); Xt[c] = pd.Categorical(Xt[c], categories=cat)
    params = dict(n_estimators=4000, learning_rate=a.lr, num_leaves=a.leaves, min_child_samples=a.min_child_samples,
                  subsample=a.subsample, subsample_freq=1, colsample_bytree=a.colsample,
                  reg_alpha=a.reg_alpha, reg_lambda=a.reg_lambda, verbose=-1, n_jobs=a.n_jobs)
    oofs, tests, per_repeat, iters = [], [], [], []
    t0 = time.time()
    for r in range(a.repeats):
        oof = np.zeros(len(y)); tst = np.zeros(len(Xt))
        for f, (tri, vai) in enumerate(StratifiedKFold(a.folds, shuffle=True, random_state=a.seed + r).split(X, y)):
            fit_i, es_i = train_test_split(tri, test_size=0.1, stratify=y[tri], random_state=a.seed + 100 * r + f)
            m = lgb.LGBMClassifier(**params, random_state=a.seed + 100 * r + f)
            m.fit(X.iloc[fit_i], y[fit_i], eval_set=[(X.iloc[es_i], y[es_i])], callbacks=[lgb.early_stopping(a.early_stopping, verbose=False)])
            oof[vai] = m.predict_proba(X.iloc[vai])[:, 1]; tst += m.predict_proba(Xt)[:, 1] / a.folds; iters.append(int(m.best_iteration_))
        ll, auc = log_loss(y, oof), roc_auc_score(y, oof)
        per_repeat.append({"repeat": r, "logloss": ll, "auc": auc, "proxy": proxy(ll, auc)}); oofs.append(oof); tests.append(tst)
        print(f"repeat {r}: logloss {ll:.5f} AUC {auc:.5f} proxy {proxy(ll, auc):.5f} ({time.time() - t0:.0f}s)", flush=True)
    oof_m, tst_m = np.mean(oofs, 0), np.mean(tests, 0)
    cf = np.zeros(len(y))
    for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=7).split(oof_m, y):
        c = LogisticRegression(C=1e6).fit(logit(oof_m[tr_i])[:, None], y[tr_i]); cf[va_i] = c.predict_proba(logit(oof_m[va_i])[:, None])[:, 1]
    ll_m, auc_m, ll_cf = log_loss(y, oof_m), roc_auc_score(y, oof_m), log_loss(y, cf)
    pr = pd.DataFrame(per_repeat)
    rec = {"name": a.name, "created": pd.Timestamp.now().isoformat(timespec="seconds"), "args": vars(a), "params": params, "n_features": len(cols),
           "per_repeat": per_repeat, "single_repeat_mean": {k: float(pr[k].mean()) for k in ("logloss", "auc", "proxy")},
           "single_repeat_std": {k: float(pr[k].std(ddof=1)) if len(pr) > 1 else None for k in ("logloss", "auc", "proxy")},
           "repeat_averaged_oof": {"logloss": ll_m, "auc": auc_m, "proxy": proxy(ll_m, auc_m)},
           "repeat_averaged_oof_crossfit_calibrated": {"logloss": float(ll_cf), "auc": float(roc_auc_score(y, cf)), "proxy": float(proxy(ll_cf, roc_auc_score(y, cf)))},
           "best_iteration_mean": float(np.mean(iters)), "best_iteration_range": [int(min(iters)), int(max(iters))],
           "test_pred_mean": float(tst_m.mean()), "oof_pred_mean": float(oof_m.mean()), "seconds": time.time() - t0,
           "provenance": {"git_commit": git_state()[0], "src_or_harness_modified_since_commit": git_state()[1], "script_sha256": sha(__file__),
                          "features_sha256": sha(ROOT / "src/features.py"), "features_v2_sha256": sha(ROOT / "src/features_v2.py"), "train_sha256": sha(ROOT / "data/raw/Train.csv"),
                          "test_sha256": sha(ROOT / "data/raw/Test.csv"), "python": platform.python_version(), "lightgbm": lgb.__version__,
                          "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    out = ROOT / "runs" / f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}"; out.mkdir(parents=True)
    np.save(out / "oof.npy", oof_m); np.save(out / "test.npy", tst_m); (out / "record.json").write_text(json.dumps(rec, indent=1))
    print(f"\nsingle repeat: logloss {rec['single_repeat_mean']['logloss']:.5f} +/- {rec['single_repeat_std']['logloss'] or 0:.5f}, "
          f"AUC {rec['single_repeat_mean']['auc']:.5f} +/- {rec['single_repeat_std']['auc'] or 0:.5f}")
    print(f"repeat-averaged OOF: logloss {ll_m:.5f} AUC {auc_m:.5f} | cross-fitted calibration: logloss {ll_cf:.5f}")
    print(f"best iteration mean {rec['best_iteration_mean']:.0f} (range {rec['best_iteration_range']}); saved {out}")


if __name__ == "__main__":
    main()
