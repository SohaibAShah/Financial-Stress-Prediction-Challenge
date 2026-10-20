"""Feature set v2: raw columns + scale-free trajectory-shape and dynamics features. All features are row-wise functions of one customer's
own columns (no statistics fitted on other rows), so train and test are transformed identically with no leakage.

Families (found by ablation on 5-fold CV, 2026-10-20; see HANDOFF):
  shape(balance / inflow / outflow)   pairwise month-to-month log ratios, log-space slope and curvature, drawdown, last vs max/min,
                                      argmin/argmax month, number of increases, recent-3 vs old-3 mean, log volatility
  rel                                 log(balance) - log(outflow), log(balance) - log(inflow), log(inflow) - log(outflow) per month
  dynamics                            net flow, outflow, inflow relative to balance; month-to-month balance change and its residual
                                      against the month's net flow; runway = balance over mean outflow (2, 3, 6 months)
m1 is the most recent month, m6 the oldest."""
import itertools
import numpy as np
import pandas as pd

MONTHS = range(1, 7)
IN_CH = ("deposit", "received", "transfer_from_bank")
OUT_CH = ("withdraw", "paybill", "merchantpay", "mm_send")


def _shape(A: np.ndarray, tag: str) -> dict:
    L = np.log1p(A); d = {}
    for i, j in itertools.combinations(range(6), 2):
        d[f"{tag}_lr_{i + 1}_{j + 1}"] = L[:, i] - L[:, j]
    t = np.arange(6) - 2.5
    d[f"{tag}_lslope"] = (L * t).sum(1) / (t ** 2).sum()
    q = t ** 2 - (t ** 2).mean()
    d[f"{tag}_lcurv"] = (L * q).sum(1) / (q ** 2).sum()
    mx = A.max(1)
    d[f"{tag}_drawdown"] = (mx - A[:, 0]) / (mx + 1)
    d[f"{tag}_last_over_max"] = (A[:, 0] + 1) / (mx + 1)
    d[f"{tag}_last_over_min"] = (A[:, 0] + 1) / (A.min(1) + 1)
    d[f"{tag}_argmin"] = A.argmin(1); d[f"{tag}_argmax"] = A.argmax(1)
    d[f"{tag}_ups"] = (np.diff(A, axis=1) > 0).sum(1)
    d[f"{tag}_recent3_vs_old3"] = (A[:, :3].mean(1) + 1) / (A[:, 3:].mean(1) + 1)
    d[f"{tag}_lvol"] = L.std(1)
    return d


def create_features_v2(df: pd.DataFrame) -> pd.DataFrame:
    f = lambda c: df[c].values.astype(float)
    bal = np.column_stack([f(f"m{m}_daily_avg_bal") for m in MONTHS])
    inn = np.column_stack([sum(f(f"m{m}_{c}_total_value") for c in IN_CH) for m in MONTHS])
    out = np.column_stack([sum(f(f"m{m}_{c}_total_value") for c in OUT_CH) for m in MONTHS])
    d = {}
    d.update(_shape(bal, "bal")); d.update(_shape(out, "out")); d.update(_shape(inn, "in"))
    for k in range(6):                       # column k is month m = k + 1
        m = k + 1
        d[f"lbal_minus_lout_m{m}"] = np.log1p(bal[:, k]) - np.log1p(out[:, k])
        d[f"lbal_minus_lin_m{m}"] = np.log1p(bal[:, k]) - np.log1p(inn[:, k])
        d[f"lin_minus_lout_m{m}"] = np.log1p(inn[:, k]) - np.log1p(out[:, k])
        d[f"netrel_m{m}"] = (inn[:, k] - out[:, k]) / (bal[:, k] + 1)
        d[f"outrel_m{m}"] = out[:, k] / (bal[:, k] + 1)
        d[f"inrel_m{m}"] = inn[:, k] / (bal[:, k] + 1)
    for k in range(5):                       # change from month m+1 to m, and what that month's flows would explain
        m = k + 1
        ch = bal[:, k] - bal[:, k + 1]
        d[f"dbal_m{m}"] = ch; d[f"dbal_rel_m{m}"] = ch / (bal[:, k + 1] + 1)
        for lag, nm in ((k, "same"), (k + 1, "prev")):
            r = ch - (inn[:, lag] - out[:, lag])
            d[f"resid_{nm}_m{m}"] = r; d[f"resid_{nm}_rel_m{m}"] = r / (bal[:, k + 1] + 1)
    for n in (2, 3, 6):
        mo, mi, mb = out[:, :n].mean(1), inn[:, :n].mean(1), bal[:, :n].mean(1)
        d[f"runway_{n}"] = bal[:, 0] / (mo + 1)
        d[f"lrunway_mean_{n}"] = np.log1p(mb) - np.log1p(mo)
        d[f"lin_lout_mean_{n}"] = np.log1p(mi) - np.log1p(mo)
    new = pd.DataFrame(d, index=df.index).replace([np.inf, -np.inf], np.nan)
    return pd.concat([df, new], axis=1)
