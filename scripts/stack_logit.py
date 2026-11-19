"""Cross-fitted logistic stacking on logits of every cached OOF member, with greedy forward selection.

Members: oof_*/oof_<m>.npy (test partner test_<m>.npy in the same folder) and top-level oof_v*.npy
(partner test_v*.npy). Meta-level members (names containing "meta") are excluded: their OOF already
went through a second-level fit. Stacking folds (seeds 7/11/13) differ from the members' own folds,
so the stacker never sees a member's in-fold predictions.

  .venv/bin/python scripts/stack_logit.py            # report only
  .venv/bin/python scripts/stack_logit.py --write    # also write submissions/sub_stack_greedy.csv (+ .json)
  --max N    stop after N members (conservative stack); --tag T names the output sub_stack_greedy_T.csv
"""
import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
y = pd.read_csv(ROOT / "data/raw/Train.csv", usecols=["liquidity_stress_next_30d"]).iloc[:, 0].values
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sig = lambda z: 1 / (1 + np.exp(-z))
score = lambda p: 0.6 * (1 - log_loss(y, p) / 0.595) + 0.4 * roc_auc_score(y, p)


def members():
    pairs = []
    for f in sorted(glob.glob(str(ROOT / "oof_*/oof_*.npy"))):
        pairs.append((f"{Path(f).parent.name}/{Path(f).stem[4:]}", f,
                      str(Path(f).parent / Path(f).name.replace("oof_", "test_", 1))))
    for f in sorted(glob.glob(str(ROOT / "oof_v*.npy"))):
        pairs.append((Path(f).stem[4:], f, str(ROOT / Path(f).name.replace("oof_", "test_", 1))))
    names, O, T = [], [], []
    for n, fo, ft in pairs:
        if "meta" in n or n.endswith("_avg") or not Path(ft).exists():
            continue
        o, t = np.load(fo), np.load(ft)
        if o.shape != y.shape or t.shape != (30000,) or not np.isfinite(o).all() or not np.isfinite(t).all():
            continue
        names.append(n); O.append(lg(o)); T.append(lg(t))
    return names, np.column_stack(O), np.column_stack(T)


def stack(O, T, cols, C=0.05, seeds=(7, 11, 13)):
    oof = np.zeros(len(y))
    for s in seeds:
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(O, y):
            m = LogisticRegression(C=C, max_iter=3000).fit(O[tr][:, cols], y[tr])
            oof[va] += m.predict_proba(O[va][:, cols])[:, 1] / len(seeds)
    full = LogisticRegression(C=C, max_iter=3000).fit(O[:, cols], y)
    return oof, full.predict_proba(T[:, cols])[:, 1], full


def main():
    names, O, T = members()
    single = sorted(((score(sig(O[:, i])), n, i) for i, n in enumerate(names)), reverse=True)
    print(f"{len(names)} members. Top singles (uncalibrated):")
    for s, n, _ in single[:10]:
        print(f"  {n:32s} {s:.5f}")
    chosen = [single[0][2]]
    best = score(stack(O, T, chosen)[0])
    print(f"start {names[chosen[0]]} + Platt: {best:.5f}")
    max_n = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 99
    tag = ("_" + sys.argv[sys.argv.index("--tag") + 1]) if "--tag" in sys.argv else ""
    while len(chosen) < max_n:
        cand = [(score(stack(O, T, chosen + [i])[0]), i) for i in range(len(names)) if i not in chosen]
        s, i = max(cand)
        if s < best + 2e-5:
            break
        chosen.append(i); best = s
        print(f"  + {names[i]:32s} -> {best:.5f}", flush=True)
    oof, test, model = stack(O, T, chosen)
    print(f"greedy stack: {len(chosen)} members, CV score {score(oof):.5f}, "
          f"LL {log_loss(y, oof):.5f}, AUC {roc_auc_score(y, oof):.5f}")
    if "--write" in sys.argv:
        ids = pd.read_csv(ROOT / "data/raw/Test.csv", usecols=["ID"])["ID"]
        out = ROOT / f"submissions/sub_stack_greedy{tag}.csv"
        pd.DataFrame({"ID": ids, "Target": test}).to_csv(out, index=False)
        sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        meta = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script_sha256=sha(__file__),
                    members=[names[i] for i in chosen],
                    weights=dict(zip([names[i] for i in chosen], model.coef_[0].round(4).tolist())),
                    intercept=float(model.intercept_[0]), cv_score=score(oof), cv_logloss=log_loss(y, oof),
                    cv_auc=roc_auc_score(y, oof), test_mean=float(test.mean()), file_sha256=sha(out))
        Path(str(out) + ".json").write_text(json.dumps(meta, indent=2))
        print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
