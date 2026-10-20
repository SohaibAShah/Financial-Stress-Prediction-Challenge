"""Build two submission files from the finished out-of-fold / test predictions (read-only on oof/ and data/raw/):
  submissions/sub_probe_constant_0150.csv        constant 0.15 (training positive rate): log loss 0.4227, AUC 0.5 on this class balance.
                                                 Only for learning how the leaderboard normalises the two metrics.
  submissions/sub_ensemble_equal_calibrated.csv  equal-weight LGB+XGB+CatBoost blend, then logit-scale (Platt) calibration fitted on the
                                                 blend's OOF predictions. AUC is unchanged by this monotone step; log loss improves.
Writes <file>.json next to each with hashes, versions and OOF metrics (provenance). Run from the project root with the project venv."""
import hashlib, json, sys, platform
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
CLIP = 1e-4
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

train = pd.read_csv(ROOT / "data/raw/Train.csv"); test = pd.read_csv(ROOT / "data/raw/Test.csv")
y = train["liquidity_stress_next_30d"].values
names = ("lgb", "xgb", "cb")
oof = np.mean([np.load(ROOT / f"oof/oof_{n}.npy") for n in names], 0)
tst = np.mean([np.load(ROOT / f"oof/test_{n}.npy") for n in names], 0)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

cf = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(oof, y):
    c = LogisticRegression(C=1e6).fit(logit(oof[a])[:, None], y[a]); cf[b] = c.predict_proba(logit(oof[b])[:, None])[:, 1]
cal = LogisticRegression(C=1e6).fit(logit(oof)[:, None], y)
final = np.clip(cal.predict_proba(logit(tst)[:, None])[:, 1], CLIP, 1 - CLIP)
const = np.full(len(test), float(y.mean()))

meta_common = {"created": pd.Timestamp.now().isoformat(timespec="seconds"), "script_sha256": sha(__file__), "python": platform.python_version(),
               "sklearn": sklearn.__version__, "numpy": np.__version__, "train_sha256": sha(ROOT / "data/raw/Train.csv"),
               "test_sha256": sha(ROOT / "data/raw/Test.csv"), "clip": CLIP,
               "inputs": {f"oof/{k}_{n}.npy": sha(ROOT / f"oof/{k}_{n}.npy") for n in names for k in ("oof", "test")}}
out = {
    "sub_probe_constant_0150.csv": (const, {"what": "constant prior probe", "oof_logloss": float(log_loss(y, np.full(len(y), y.mean()))), "oof_auc": 0.5}),
    "sub_ensemble_equal_calibrated.csv": (final, {"what": "equal GBDT blend + Platt scaling", "oof_logloss_raw_blend": float(log_loss(y, oof)),
        "oof_auc_raw_blend": float(roc_auc_score(y, oof)), "oof_logloss_crossfitted_calibrated": float(log_loss(y, cf)),
        "oof_auc_crossfitted_calibrated": float(roc_auc_score(y, cf)), "calibrator_slope": float(cal.coef_[0, 0]),
        "calibrator_intercept": float(cal.intercept_[0]), "note": "OOF predictions come from early-stopped fold models (mildly optimistic); test = mean of fold models"}),
}
for fn, (p, m) in out.items():
    path = ROOT / "submissions" / fn
    assert not path.exists(), f"refusing to overwrite {path}"
    sub = pd.DataFrame({"ID": test["ID"], "Target": p})
    assert len(sub) == 30000 and sub.Target.notna().all() and sub.Target.between(0, 1).all() and list(sub.columns) == ["ID", "Target"]
    sub.to_csv(path, index=False)
    (ROOT / "submissions" / (fn + ".json")).write_text(json.dumps({**meta_common, **m, "file_sha256": sha(path), "target_mean": float(p.mean()),
                                                                  "target_min": float(p.min()), "target_max": float(p.max())}, indent=1))
    print(f"{fn}: rows {len(sub)}, mean {p.mean():.4f}, min {p.min():.5f}, max {p.max():.5f}")
