"""Turn a cv_harness run into a calibrated Zindi submission file (never overwrites).

  .venv/bin/python scripts/make_submission_from_run.py --run runs/lgb_v2_v1_<time> --name sub_lgb_v2_calibrated
Calibration: logit-scale Platt scaling fitted on the run's repeat-averaged OOF predictions (monotone, so AUC is unchanged), applied to the run's
test predictions (mean of all fold models); clipped to [1e-4, 1-1e-4]. Writes submissions/<name>.csv and <name>.csv.json (provenance)."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--name", required=True); ap.add_argument("--clip", type=float, default=1e-4)
a = ap.parse_args()
run = ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)
y = pd.read_csv(ROOT / "data/raw/Train.csv")["liquidity_stress_next_30d"].values; test = pd.read_csv(ROOT / "data/raw/Test.csv")
oof, tst = np.load(run / "oof.npy"), np.load(run / "test.npy"); rec = json.loads((run / "record.json").read_text())
cf = np.zeros(len(y))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(oof, y):
    c = LogisticRegression(C=1e6).fit(logit(oof[tr])[:, None], y[tr]); cf[va] = c.predict_proba(logit(oof[va])[:, None])[:, 1]
cal = LogisticRegression(C=1e6).fit(logit(oof)[:, None], y)
final = np.clip(cal.predict_proba(logit(tst)[:, None])[:, 1], a.clip, 1 - a.clip)
path = ROOT / "submissions" / f"{a.name}.csv"; assert not path.exists(), f"refusing to overwrite {path}"
sub = pd.DataFrame({"ID": test["ID"], "Target": final})
assert len(sub) == 30000 and sub.Target.notna().all() and sub.Target.between(0, 1).all()
sub.to_csv(path, index=False)
est = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc
meta = {"run": str(run.relative_to(ROOT)), "run_record_sha256": sha(run / "record.json"), "oof_sha256": sha(run / "oof.npy"), "test_sha256": sha(run / "test.npy"),
        "file_sha256": sha(path), "clip": a.clip, "calibrator_slope": float(cal.coef_[0, 0]), "calibrator_intercept": float(cal.intercept_[0]),
        "oof_logloss_raw": float(log_loss(y, oof)), "oof_auc": float(roc_auc_score(y, oof)), "oof_logloss_crossfit_calibrated": float(log_loss(y, cf)),
        "estimated_leaderboard_score_from_oof": float(est(log_loss(y, cf), roc_auc_score(y, cf))), "target_mean": float(final.mean()),
        "note": "estimate uses the verified formula 0.6*(1-LL/0.595)+0.4*AUC on repeat-averaged OOF; the previous submission scored about +0.007 above its OOF estimate",
        "run_provenance": rec["provenance"], "run_args": rec["args"]}
Path(str(path) + ".json").write_text(json.dumps(meta, indent=1))
print(f"{path.name}: mean {final.mean():.4f} min {final.min():.5f} max {final.max():.5f} | slope {cal.coef_[0,0]:.3f} | OOF logloss {meta['oof_logloss_raw']:.5f} -> {meta['oof_logloss_crossfit_calibrated']:.5f}, AUC {meta['oof_auc']:.5f} | estimated score {meta['estimated_leaderboard_score_from_oof']:.4f}")
