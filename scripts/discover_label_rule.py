import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score, log_loss

print("=" * 80)
print(" STEP 1: DISCOVERING THE LABEL DEFINITION OF LIQUIDITY_STRESS_NEXT_30D ")
print("=" * 80)

train = pd.read_csv("data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values
print(f"Total train: {len(train)}, Positive rate: {y.mean():.4f} ({y.sum()} / {len(train)})")

# Let's inspect the correlation of basic indicators and check extreme purity subsets
# Channels: deposit, withdraw, transfer_from_bank, mm_send, received, paybill, merchantpay, daily_avg_bal

# Define monthly total inflows and outflows for m1..m6
# Note from data_dictionary: M1 is most recent month, M6 is oldest month!
for m in range(1, 7):
    train[f"m{m}_inflow"] = (
        train[f"m{m}_deposit_total_value"].fillna(0) +
        train[f"m{m}_received_total_value"].fillna(0) +
        train[f"m{m}_transfer_from_bank_total_value"].fillna(0)
    )
    train[f"m{m}_outflow"] = (
        train[f"m{m}_withdraw_total_value"].fillna(0) +
        train[f"m{m}_mm_send_total_value"].fillna(0) +
        train[f"m{m}_paybill_total_value"].fillna(0) +
        train[f"m{m}_merchantpay_total_value"].fillna(0)
    )
    train[f"m{m}_net_flow"] = train[f"m{m}_inflow"] - train[f"m{m}_outflow"]
    train[f"m{m}_runway"] = (train[f"m{m}_daily_avg_bal"].fillna(0) + 1.0) / (train[f"m{m}_outflow"] + 1.0)

# 3-month averages
train["rec3_inflow"] = (train["m1_inflow"] + train["m2_inflow"] + train["m3_inflow"]) / 3.0
train["rec3_outflow"] = (train["m1_outflow"] + train["m2_outflow"] + train["m3_outflow"]) / 3.0
train["rec3_bal"] = (train["m1_daily_avg_bal"].fillna(0) + train["m2_daily_avg_bal"].fillna(0) + train["m3_daily_avg_bal"].fillna(0)) / 3.0
train["rec3_runway"] = (train["rec3_bal"] + 1.0) / (train["rec3_outflow"] + 1.0)

train["old3_inflow"] = (train["m4_inflow"] + train["m5_inflow"] + train["m6_inflow"]) / 3.0
train["old3_outflow"] = (train["m4_outflow"] + train["m5_outflow"] + train["m6_outflow"]) / 3.0
train["old3_bal"] = (train["m4_daily_avg_bal"].fillna(0) + train["m5_daily_avg_bal"].fillna(0) + train["m6_daily_avg_bal"].fillna(0)) / 3.0

print("\n--- Testing Single Decision Stumps (Depth 1 & Depth 2) on Core Structural Variables ---")
features_to_test = [
    # M1 immediate state
    "m1_daily_avg_bal", "m1_inflow", "m1_outflow", "m1_net_flow", "m1_runway",
    "m1_deposit_volume", "m1_withdraw_volume", "x_90_d_activity_rate",
    # M6 state
    "m6_daily_avg_bal", "m6_inflow", "m6_outflow", "m6_net_flow", "m6_runway",
    # 3-month aggregate state
    "rec3_inflow", "rec3_outflow", "rec3_bal", "rec3_runway",
    # Ratios and Differences
    "arpu", "age"
]

# Additional structural combinations
train["bal_ratio_m1_m6"] = (train["m1_daily_avg_bal"].fillna(0) + 1) / (train["m6_daily_avg_bal"].fillna(0) + 10)
train["bal_diff_m1_m6"] = train["m1_daily_avg_bal"].fillna(0) - train["m6_daily_avg_bal"].fillna(0)
train["inflow_ratio_m1_m6"] = (train["m1_inflow"] + 1) / (train["m6_inflow"] + 10)
train["outflow_ratio_m1_m6"] = (train["m1_outflow"] + 1) / (train["m6_outflow"] + 10)
train["bal_m1_over_outflow_rec3"] = (train["m1_daily_avg_bal"].fillna(0) + 1) / (train["rec3_outflow"] + 1)
train["bal_trend_x_outflow"] = (train["m1_daily_avg_bal"].fillna(0) - train["m2_daily_avg_bal"].fillna(0)) * (train["m1_outflow"] + 1)

features_to_test += [
    "bal_ratio_m1_m6", "bal_diff_m1_m6", "inflow_ratio_m1_m6", "outflow_ratio_m1_m6",
    "bal_m1_over_outflow_rec3", "bal_trend_x_outflow"
]

stump_results = []
for f in features_to_test:
    vals = train[f].fillna(train[f].median()).values.reshape(-1, 1)
    tree = DecisionTreeClassifier(max_depth=1, random_state=42)
    tree.fit(vals, y)
    preds = tree.predict_proba(vals)[:, 1]
    auc = roc_auc_score(y, preds)
    ll = log_loss(y, np.clip(preds, 1e-6, 1 - 1e-6))
    threshold = tree.tree_.threshold[0]
    left_n = tree.tree_.n_node_samples[1]
    right_n = tree.tree_.n_node_samples[2]
    left_p = tree.tree_.value[1][0][1] / left_n
    right_p = tree.tree_.value[2][0][1] / right_n
    max_purity = max(abs(left_p - 0.15), abs(right_p - 0.15))
    stump_results.append((f, auc, ll, threshold, left_n, left_p, right_n, right_p, max_purity))

stump_results.sort(key=lambda x: x[1], reverse=True)
print(f"{'Feature':30s} | {'AUC':7s} | {'LogLoss':7s} | {'Threshold':12s} | {'Left (N, Rate)':22s} | {'Right (N, Rate)':22s}")
print("-" * 115)
for f, auc, ll, th, ln, lp, rn, rp, _ in stump_results[:20]:
    print(f"{f:30s} | {auc:.5f} | {ll:.5f} | {th:12.4f} | {ln:6d} ({lp:.4f})       | {rn:6d} ({rp:.4f})")
