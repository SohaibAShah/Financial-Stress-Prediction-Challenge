import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
target = "liquidity_stress_next_30d"

f = lambda c: train[c].values.astype(float)

new_f = {}

# 1. Peak to Trough Liquidity Collapse
max_bal = np.maximum.reduce([f(f"m{m}_daily_avg_bal") for m in range(1, 7)])
min_recent_bal = np.minimum.reduce([f(f"m{m}_daily_avg_bal") for m in range(1, 4)])
new_f["bal_peak_to_recent_min_drop"] = max_bal - min_recent_bal
new_f["bal_peak_to_recent_min_ratio"] = (min_recent_bal + 1.0) / (max_bal + 10.0)

# 2. Month-over-Month Urgent Acceleration (m1 vs m2, m2 vs m3)
new_f["wdr_val_m1_vs_m2_ratio"] = (f("m1_withdraw_total_value") + 1.0) / (f("m2_withdraw_total_value") + 10.0)
new_f["wdr_val_m2_vs_m3_ratio"] = (f("m2_withdraw_total_value") + 1.0) / (f("m3_withdraw_total_value") + 10.0)
new_f["dep_val_m1_vs_m2_ratio"] = (f("m1_deposit_total_value") + 1.0) / (f("m2_deposit_total_value") + 10.0)
new_f["dep_val_m2_vs_m3_ratio"] = (f("m2_deposit_total_value") + 1.0) / (f("m3_deposit_total_value") + 10.0)

# 3. Emergency Single Drain / Lumpiness
new_f["m1_emergency_drain_ratio"] = f("m1_withdraw_highest_amount") / (f("m1_daily_avg_bal") + 10.0)
new_f["m2_emergency_drain_ratio"] = f("m2_withdraw_highest_amount") / (f("m2_daily_avg_bal") + 10.0)
new_f["m1_wdr_lumpiness"] = f("m1_withdraw_highest_amount") / (f("m1_withdraw_total_value") + 10.0)

# 4. Fixed Burden / Bill Pressure relative to Balance
new_f["arpu_to_bal_m1"] = f("arpu") / (f("m1_daily_avg_bal") + 10.0)
new_f["paybill_to_bal_m1"] = f("m1_paybill_total_value") / (f("m1_daily_avg_bal") + 10.0)
new_f["paybill_to_dep_m1"] = f("m1_paybill_total_value") / (f("m1_deposit_total_value") + 10.0)

# 5. Consecutive Drawdown Count
# Did balance drop from m4->m3, m3->m2, m2->m1?
drop_43 = (f("m3_daily_avg_bal") < f("m4_daily_avg_bal"))
drop_32 = (f("m2_daily_avg_bal") < f("m3_daily_avg_bal"))
drop_21 = (f("m1_daily_avg_bal") < f("m2_daily_avg_bal"))
new_f["consecutive_bal_drop_steps"] = drop_43.astype(float) + drop_32.astype(float) + drop_21.astype(float)
new_f["triple_drop_flag"] = (drop_43 & drop_32 & drop_21).astype(float)

df_eval = pd.DataFrame(new_f)
print("--- CANDIDATE V7 FEATURES CORRELATION WITH TARGET ---")
for col in df_eval.columns:
    corr = df_eval[col].corr(train[target])
    print(f"  {col:32s}: {corr:+.5f}")
