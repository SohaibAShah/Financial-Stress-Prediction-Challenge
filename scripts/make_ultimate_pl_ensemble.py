import os
import sys
import time
import json
import hashlib
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLIP = 1e-4
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc


def main():
    print("=" * 72)
    print(" MASTER SUPER-ENSEMBLE (V3 + V4 + V5 + PSEUDO-LABELS) ")
    print(" Combining All Model Generations & Semi-Supervised Predictions ")
    print("=" * 72)

    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    y_true = train_df["liquidity_stress_next_30d"].values
    test_ids = test_df["ID"].values

    models = [
        ("v3_cb", ROOT / "oof_v3/oof_cb.npy", ROOT / "oof_v3/test_cb.npy"),
        ("v4_cb", ROOT / "oof_v4/oof_cb.npy", ROOT / "oof_v4/test_cb.npy"),
        ("v4_lgb", ROOT / "oof_v4/oof_lgb.npy", ROOT / "oof_v4/test_lgb.npy"),
        ("v4_xgb", ROOT / "oof_v4/oof_xgb.npy", ROOT / "oof_v4/test_xgb.npy"),
        ("v5_cb", ROOT / "oof_v5/oof_cb.npy", ROOT / "oof_v5/test_cb.npy"),
        ("pl_cb", ROOT / "oof_pl/oof_cb.npy", ROOT / "oof_pl/test_cb.npy"),
        ("pl_lgb", ROOT / "oof_pl/oof_lgb.npy", ROOT / "oof_pl/test_lgb.npy"),
        ("pl_xgb", ROOT / "oof_pl/oof_xgb.npy", ROOT / "oof_pl/test_xgb.npy"),
    ]

    oofs = []
    tests = []
    names = []

    print("\n--- Model Pool OOF Performance ---")
    for name, oof_p, test_p in models:
        oof = np.load(oof_p)
        tst = np.load(test_p)
        ll = log_loss(y_true, np.clip(oof, 1e-15, 1 - 1e-15))
        auc = roc_auc_score(y_true, oof)
        print(f"  {name:10s} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy Score: {proxy(ll, auc):.5f}")
        oofs.append(oof)
        tests.append(tst)
        names.append(name)

    oofs = np.array(oofs)  # shape: (n_models, n_train)
    tests = np.array(tests)  # shape: (n_models, n_test)

    # Optimal Blending via Nelder-Mead on LogLoss
    def loss_func(w):
        w = np.maximum(w, 0)
        s = np.sum(w)
        if s == 0:
            return 999.0
        w = w / s
        p = np.dot(w, oofs)
        return log_loss(y_true, np.clip(p, 1e-15, 1 - 1e-15))

    init_w = np.ones(len(names)) / len(names)
    res = minimize(loss_func, init_w, method="Nelder-Mead", options={"maxiter": 5000, "xatol": 1e-5, "fatol": 1e-6})
    best_w = np.maximum(res.x, 0)
    best_w = best_w / np.sum(best_w)

    print("\n--- Optimal Ensemble Weights ---")
    weight_dict = {}
    for name, w in zip(names, best_w):
        weight_dict[name] = round(float(w), 4)
        print(f"  {name:10s}: {w:6.4f} ({w*100:5.1f}%)")

    oof_blend = np.dot(best_w, oofs)
    test_blend = np.dot(best_w, tests)

    ll_raw = log_loss(y_true, np.clip(oof_blend, 1e-15, 1 - 1e-15))
    auc_raw = roc_auc_score(y_true, oof_blend)
    score_raw = proxy(ll_raw, auc_raw)
    print(f"\nRaw Super-Ensemble OOF     -> LogLoss: {ll_raw:.5f} | AUC: {auc_raw:.5f} | Proxy Score: {score_raw:.5f}")

    # Cross-fitted Platt Calibration
    cf = np.zeros(len(y_true))
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for tr, va in skf.split(oof_blend, y_true):
        c = LogisticRegression(C=1e6).fit(logit(oof_blend[tr])[:, None], y_true[tr])
        cf[va] = c.predict_proba(logit(oof_blend[va])[:, None])[:, 1]

    cal = LogisticRegression(C=1e6).fit(logit(oof_blend)[:, None], y_true)
    test_cal = np.clip(cal.predict_proba(logit(test_blend)[:, None])[:, 1], CLIP, 1 - CLIP)

    ll_cal = log_loss(y_true, np.clip(cf, 1e-15, 1 - 1e-15))
    auc_cal = roc_auc_score(y_true, cf)
    score_cal = proxy(ll_cal, auc_cal)
    print(f"Calibrated Super-Ensemble -> LogLoss: {ll_cal:.5f} | AUC: {auc_cal:.5f} | Proxy Score: {score_cal:.5f}")
    print(f"Platt Calibrator           -> Slope: {cal.coef_[0,0]:.4f}, Intercept: {cal.intercept_[0]:.4f}")

    # Export Master Super-Ensemble Submission
    out_path = ROOT / "submissions/sub_master_pl_super_ensemble.csv"
    sub = pd.DataFrame({"ID": test_ids, "Target": test_cal})
    assert len(sub) == 30000, f"Expected 30000 rows, got {len(sub)}"
    assert not sub["Target"].isnull().any(), "Target contains nulls!"
    assert sub["Target"].min() >= 0.0 and sub["Target"].max() <= 1.0, "Target out of bounds!"
    assert list(sub.columns) == ["ID", "Target"]

    sub.to_csv(out_path, index=False)

    json_path = ROOT / "submissions/sub_master_pl_super_ensemble.csv.json"
    record = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "what": "Master Super-Ensemble combining v3, v4, v5 and Semi-Supervised Pseudo-Labeled Models with Cross-Fitted Platt Calibration",
        "weights": weight_dict,
        "oof_logloss_raw": round(float(ll_raw), 5),
        "oof_auc_raw": round(float(auc_raw), 5),
        "oof_logloss_crossfit_calibrated": round(float(ll_cal), 5),
        "oof_auc_crossfit_calibrated": round(float(auc_cal), 5),
        "estimated_leaderboard_score_from_oof": round(float(score_cal), 5),
        "calibrator_slope": round(float(cal.coef_[0, 0]), 4),
        "calibrator_intercept": round(float(cal.intercept_[0]), 4),
        "file_sha256": sha(out_path),
        "target_mean": round(float(test_cal.mean()), 5),
        "target_min": round(float(test_cal.min()), 6),
        "target_max": round(float(test_cal.max()), 6)
    }
    json_path.write_text(json.dumps(record, indent=2))

    print(f"\nSaved Master Submission: {out_path.name}")
    print(f"  SHA256: {sha(out_path)}")
    print(f"  Mean: {test_cal.mean():.4f} | Min: {test_cal.min():.5f} | Max: {test_cal.max():.5f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
