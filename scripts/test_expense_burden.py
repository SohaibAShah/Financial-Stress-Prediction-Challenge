import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
target = "liquidity_stress_next_30d"

f = lambda c: train[c].values.astype(float)

new_f = {}

# Living expenses (Merchant + Paybill)
for m in range(1, 7):
    exp = f(f"m{m}_merchantpay_total_value") + f(f"m{m}_paybill_total_value")
    bal = f(f"m{m}_daily_avg_bal")
    dep = f(f"m{m}_deposit_total_value")
    new_f[f"living_exp_to_bal_m{m}"] = exp / (bal + 10.0)
    new_f[f"living_exp_to_dep_m{m}"] = exp / (dep + 10.0)
    new_f[f"living_exp_m{m}"] = exp

# Recent vs Prior Living Expenses
recent_exp = new_f["living_exp_m1"] + new_f["living_exp_m2"] + new_f["living_exp_m3"]
prior_exp = new_f["living_exp_m4"] + new_f["living_exp_m5"] + new_f["living_exp_m6"]

new_f["living_exp_recent_vs_prior_ratio"] = (recent_exp + 1.0) / (prior_exp + 10.0)
new_f["living_exp_recent_vs_prior_diff"] = recent_exp - prior_exp

# Living expense burden relative to recent 3m balance
recent_bal = (f("m1_daily_avg_bal") + f("m2_daily_avg_bal") + f("m3_daily_avg_bal")) / 3.0
new_f["recent_exp_to_recent_bal_ratio"] = (recent_exp / 3.0) / (recent_bal + 10.0)

# P2P Send vs Received (Social safety net depletion: sending out vs receiving help)
p2p_sent_recent = sum(f(f"m{m}_mm_send_total_value") for m in [1, 2, 3])
p2p_recv_recent = sum(f(f"m{m}_received_total_value") for m in [1, 2, 3])
new_f["p2p_net_outflow_recent"] = p2p_sent_recent - p2p_recv_recent
new_f["p2p_send_over_recv_recent"] = (p2p_sent_recent + 1.0) / (p2p_recv_recent + 10.0)

df_exp = pd.DataFrame(new_f)
print("--- EXPENSE BURDEN & SAFETY NET CORRELATION WITH TARGET ---")
for col in df_exp.columns:
    corr = df_exp[col].corr(train[target])
    print(f"  {col:34s}: {corr:+.5f}")
