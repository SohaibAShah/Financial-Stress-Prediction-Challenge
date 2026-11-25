"""Compact block features: for every monthly metric, recent block (m1-3) vs prior block (m4-6) log-ratio + block log levels."""
import numpy as np, pandas as pd
IN_CH = ["deposit", "received", "transfer_from_bank"]; OUT_CH = ["withdraw", "mm_send", "paybill", "merchantpay"]

def block_features(df):
    f = lambda c: df[c].values.astype(float)
    metrics = sorted({c.split('_', 1)[1] for c in df.columns if c[:2] in ('m1',)})
    d = {}
    def add(name, A):
        r, p = A[:, :3].mean(1), A[:, 3:].mean(1)
        d[f"{name}_lr"] = np.log1p(r) - np.log1p(p); d[f"{name}_lrec"] = np.log1p(r); d[f"{name}_lpri"] = np.log1p(p)
        d[f"{name}_l1"] = np.log1p(A[:, 0])
    for mt in metrics: add(mt, np.column_stack([f(f"m{m}_{mt}") for m in range(1, 7)]))
    inn = np.column_stack([sum(f(f"m{m}_{c}_total_value") for c in IN_CH) for m in range(1, 7)])
    out = np.column_stack([sum(f(f"m{m}_{c}_total_value") for c in OUT_CH) for m in range(1, 7)])
    exp = np.column_stack([f(f"m{m}_paybill_total_value") + f(f"m{m}_merchantpay_total_value") for m in range(1, 7)])
    for nm, A in (("IN", inn), ("OUT", out), ("EXP", exp)): add(nm, A)
    bal = np.column_stack([f(f"m{m}_daily_avg_bal") for m in range(1, 7)])
    for nm in ("IN", "OUT"): d[f"bal_over_{nm}_rec"] = d["daily_avg_bal_lrec"] - d[f"{nm}_lrec"]
    d["IN_minus_OUT_rec"] = d["IN_lrec"] - d["OUT_lrec"]; d["IN_minus_OUT_pri"] = d["IN_lpri"] - d["OUT_lpri"]
    d["bal_lslope"] = (np.log1p(bal) * (np.arange(6) - 2.5)).sum(1) / 17.5
    d["log_arpu"] = np.log1p(f("arpu")); d["age"] = f("age"); d["act"] = f("x_90_d_activity_rate")
    return pd.DataFrame(d, index=df.index)
