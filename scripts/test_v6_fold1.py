import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v5 import create_features_v5
from src.utils import evaluate_metrics

train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)

target_col = "liquidity_stress_next_30d"
y = train_df[target_col].values

print("Computing base v5 features...")
df_v5 = create_features_v5(train_df, ref_df=full_df)

# Now add Regime Change & Quarter-over-Quarter Cliff Features
print("Adding Regime Change Features...")
new_feats = {}

# 1. 3-Month Block Balance Regime
recent_bal = (train_df["m1_daily_avg_bal"] + train_df["m2_daily_avg_bal"] + train_df["m3_daily_avg_bal"]) / 3.0
prior_bal = (train_df["m4_daily_avg_bal"] + train_df["m5_daily_avg_bal"] + train_df["m6_daily_avg_bal"]) / 3.0
new_feats["bal_recent_vs_prior_diff"] = recent_bal - prior_bal
new_feats["bal_recent_vs_prior_ratio"] = recent_bal / (prior_bal + 10.0)
new_feats["bal_pct_collapse"] = (recent_bal - prior_bal) / (prior_bal + 10.0)

# 2. 3-Month Block Net Flow & Cash Destruction
recent_flow = sum(train_df[f"m{i}_deposit_total_value"] - train_df[f"m{i}_withdraw_total_value"] for i in [1, 2, 3])
prior_flow = sum(train_df[f"m{i}_deposit_total_value"] - train_df[f"m{i}_withdraw_total_value"] for i in [4, 5, 6])
new_feats["flow_recent_vs_prior_diff"] = recent_flow - prior_flow
new_feats["flow_recent_3m_sum"] = recent_flow
new_feats["flow_prior_3m_sum"] = prior_flow
new_feats["consecutive_negative_flow_3m"] = (
    ((train_df["m1_deposit_total_value"] < train_df["m1_withdraw_total_value"]).astype(int)) +
    ((train_df["m2_deposit_total_value"] < train_df["m2_withdraw_total_value"]).astype(int)) +
    ((train_df["m3_deposit_total_value"] < train_df["m3_withdraw_total_value"]).astype(int))
)

# 3. Channel Specific Shifts (Withdrawal Surges vs Deposit Freezes)
for prefix in ["deposit_total_value", "withdraw_total_value", "deposit_volume", "withdraw_volume", "deposit_agents", "withdraw_agents"]:
    r_sum = sum(train_df[f"m{i}_{prefix}"] for i in [1, 2, 3])
    p_sum = sum(train_df[f"m{i}_{prefix}"] for i in [4, 5, 6])
    new_feats[f"{prefix}_recent_vs_prior_diff"] = r_sum - p_sum
    new_feats[f"{prefix}_recent_vs_prior_ratio"] = r_sum / (p_sum + 0.1)

# 4. Burn Rate Runway
net_outflow_3m = np.maximum(0, -recent_flow)
new_feats["cash_burn_runway_m1"] = train_df["m1_daily_avg_bal"] / (net_outflow_3m / 3.0 + 10.0)
new_feats["is_burning_cash_rapidly"] = ((recent_flow < 0) & (train_df["m1_daily_avg_bal"] < recent_bal)).astype(int)

# Combine with v5
new_df = pd.DataFrame(new_feats, index=train_df.index)
df_v6 = pd.concat([df_v5, new_df], axis=1)

cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
feature_cols = [c for c in df_v6.columns if c not in ("ID", target_col)]
for c in cats:
    df_v6[c] = df_v6[c].astype(str).fillna("missing")

print(f"Total features in v6: {len(feature_cols)}")

# Run Fold 1 Benchmark
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(df_v6, y))

X_tr = df_v6.iloc[trn_idx][feature_cols]
y_tr = y[trn_idx]
X_va = df_v6.iloc[val_idx][feature_cols]
y_va = y[val_idx]

print("\n--- Training CatBoost Fold 1 with Feature Set v6 ---")
t0 = time.time()
cb = CatBoostClassifier(
    iterations=1600,
    learning_rate=0.04,
    depth=6,
    l2_leaf_reg=3.0,
    loss_function='Logloss',
    eval_metric='Logloss',
    early_stopping_rounds=80,
    random_seed=42,
    thread_count=3,
    verbose=False
)
cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cats, use_best_model=True)
p_cb = cb.predict_proba(X_va)[:, 1]
ll, auc = evaluate_metrics(y_va, p_cb)
proxy = 0.6 * (1 - ll / 0.595) + 0.4 * auc

print(f"Fold 1 CatBoost v6 Result:")
print(f"  Log Loss: {ll:.5f} (Previous v4: 0.22941, v5: 0.22915)")
print(f"  ROC-AUC : {auc:.5f} (Previous v4: 0.92243, v5: 0.92238)")
print(f"  Proxy   : {proxy:.5f} (Previous v4: 0.73783, v5: 0.73792)")
print(f"  Iterations: {cb.get_best_iteration()} ({time.time()-t0:.1f}s)")

# Top 15 feature importances
imp = pd.Series(cb.get_feature_importance(), index=feature_cols).sort_values(ascending=False)
print("\nTop 15 Most Important Features in CatBoost v6:")
print(imp.head(15))
