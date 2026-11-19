"""v25: honest-OOF CatBoost (v12 features/params) + full-data multi-seed refit for the test predictions.

Same features (create_features_v11 + src/top250_features.json) and CatBoost settings as
scripts/train_ensemble_v12_top250_world.py (depth 5 / L2 8 and depth 6 / L2 4, lr 0.035).
Two changes:
  1. OOF is honest: early stopping uses an inner 10% split of each training fold, never the scored fold.
  2. Test predictions come from models refit on all 40,000 rows, with the iteration count set from the
     honest CV (median best iteration x 1.15 for 25% more data), averaged over 5 seeds.

Output: oof_v25/oof_cb_d{5,6}.npy (honest OOF), oof_v25/test_cb_d{5,6}.npy (full refit), run.json.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v11 import create_features_v11  # noqa: E402

OUT = ROOT / "oof_v25"
CONFIGS = {"cb_d5": dict(depth=5, l2_leaf_reg=8.0), "cb_d6": dict(depth=6, l2_leaf_reg=4.0)}
BASE = dict(learning_rate=0.035, subsample=0.8, loss_function="Logloss", eval_metric="Logloss", thread_count=4,
            verbose=False)
CV_SEEDS, REFIT_SEEDS = [42, 100, 2024], [42, 100, 2024, 7, 314]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
score = lambda y, p: 0.6 * (1 - log_loss(y, p) / 0.595) + 0.4 * roc_auc_score(y, p)


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    train = pd.read_csv(ROOT / "data/raw/Train.csv")
    test = pd.read_csv(ROOT / "data/raw/Test.csv")
    full = pd.concat([train, test], ignore_index=True)
    y = train["liquidity_stress_next_30d"].values
    Xtr, Xte = create_features_v11(train, ref_df=full), create_features_v11(test, ref_df=full)
    feats = json.loads((ROOT / "src/top250_features.json").read_text())
    cats = [c for c in ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
            if c in feats]
    X, Xt = Xtr[feats].copy(), Xte[feats].copy()
    for c in cats:
        X[c] = X[c].astype(str).fillna("missing"); Xt[c] = Xt[c].astype(str).fillna("missing")
    print(f"features {X.shape} in {time.time() - t0:.0f}s", flush=True)

    record = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script_sha256=sha(__file__),
                  features_sha256=sha(ROOT / "src/features_v11.py"), top250_sha256=sha(ROOT / "src/top250_features.json"),
                  train_sha256=sha(ROOT / "data/raw/Train.csv"), test_sha256=sha(ROOT / "data/raw/Test.csv"), models={})
    for name, cfg in CONFIGS.items():
        oof, iters = np.zeros(len(y)), []
        for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
            for s in CV_SEEDS:
                fit_i, es_i = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=s + fold)
                m = CatBoostClassifier(iterations=3000, early_stopping_rounds=100, random_seed=s + fold * 11, **BASE, **cfg)
                m.fit(X.iloc[fit_i], y[fit_i], eval_set=(X.iloc[es_i], y[es_i]), cat_features=cats, use_best_model=True)
                oof[va] += m.predict_proba(X.iloc[va])[:, 1] / len(CV_SEEDS)
                iters.append(m.get_best_iteration())
            print(f"  {name} fold {fold + 1}: iters so far median {np.median(iters):.0f} ({time.time() - t0:.0f}s)", flush=True)
        n_full = int(round(np.median(iters) * 1.15))
        print(f"{name}: honest OOF LL {log_loss(y, oof):.5f} AUC {roc_auc_score(y, oof):.5f} score {score(y, oof):.5f}; "
              f"refit iterations {n_full}", flush=True)
        pt = np.zeros(len(Xt))
        for s in REFIT_SEEDS:
            m = CatBoostClassifier(iterations=n_full, random_seed=s, **BASE, **cfg)
            m.fit(X, y, cat_features=cats)
            pt += m.predict_proba(Xt)[:, 1] / len(REFIT_SEEDS)
        np.save(OUT / f"oof_{name}.npy", oof); np.save(OUT / f"test_{name}.npy", pt)
        record["models"][name] = dict(cfg=cfg, cv_iters=[int(i) for i in iters], refit_iterations=n_full,
                                      oof_logloss=log_loss(y, oof), oof_auc=roc_auc_score(y, oof), oof_score=score(y, oof),
                                      test_mean=float(pt.mean()))
        print(f"{name}: refit done, test mean {pt.mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
    record["seconds"] = time.time() - t0
    (OUT / "run.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
