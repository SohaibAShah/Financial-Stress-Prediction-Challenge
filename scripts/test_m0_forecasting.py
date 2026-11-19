import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')

# Balances: m6, m5, m4, m3, m2 -> predict m1
# Let's test simple forecasting methods for m1 balance:
# 1. Persistence: bal_m1_pred = bal_m2
# 2. Linear extrapolation from (m3, m2): bal_m1_pred = bal_m2 + (bal_m2 - bal_m3)
# 3. 3-point regression: bal_m1_pred = 3*bal_m2 - 3*bal_m3 + bal_m4
# 4. Cashflow accounting: bal_m1_pred = bal_m2 + (in_m2 - out_m2)

bal_m1 = train['m1_daily_avg_bal'].fillna(0).values
bal_m2 = train['m2_daily_avg_bal'].fillna(0).values
bal_m3 = train['m3_daily_avg_bal'].fillna(0).values
bal_m4 = train['m4_daily_avg_bal'].fillna(0).values

in_ch = ["deposit", "received", "transfer_from_bank"]
out_ch = ["withdraw", "paybill", "merchantpay", "mm_send"]

in_m2 = sum(train[f"m2_{c}_total_value"].fillna(0).values for c in in_ch)
out_m2 = sum(train[f"m2_{c}_total_value"].fillna(0).values for c in out_ch)

pred_persist = bal_m2
pred_trend2 = bal_m2 + (bal_m2 - bal_m3)
pred_trend3 = 2.0 * bal_m2 - bal_m3
pred_cf = bal_m2 + (in_m2 - out_m2)

for name, p in [('Persistence (m2)', pred_persist),
                ('Linear 2m trend (m2 + m2-m3)', pred_trend2),
                ('Cashflow accounting (m2 + net2)', pred_cf)]:
    corr = np.corrcoef(p, bal_m1)[0, 1]
    rmse = np.sqrt(mean_squared_error(bal_m1, p))
    print(f"{name:35s} | Corr with actual m1: {corr:.5f} | RMSE: {rmse:.1f}")

# Now, what about correlation with liquidity_stress_next_30d?
y = train['liquidity_stress_next_30d'].values
# Now if we predict m0 (future month 7) balance:
pred_m0_persist = bal_m1
pred_m0_trend2 = bal_m1 + (bal_m1 - bal_m2)
pred_m0_trend3 = bal_m1 + (bal_m1 - bal_m3) / 2.0

in_m1 = sum(train[f"m1_{c}_total_value"].fillna(0).values for c in in_ch)
out_m1 = sum(train[f"m1_{c}_total_value"].fillna(0).values for c in out_ch)
pred_m0_cf = bal_m1 + (in_m1 - out_m1)

print("\nCorrelation of predicted m0 balance with liquidity_stress_next_30d:")
for name, p in [('m1 (Persistence)', pred_m0_persist),
                ('m0 trend (m1 + m1-m2)', pred_m0_trend2),
                ('m0 trend (m1 + (m1-m3)/2)', pred_m0_trend3),
                ('m0 cashflow (m1 + net1)', pred_m0_cf)]:
    corr = np.corrcoef(p, y)[0, 1]
    # Also check runway
    runway = (np.maximum(0, p) + 1.0) / (out_m1 + 1.0)
    corr_runway = np.corrcoef(np.log1p(runway), y)[0, 1]
    print(f"{name:30s} | Bal corr: {corr:+.5f} | Log(Runway) corr: {corr_runway:+.5f}")
