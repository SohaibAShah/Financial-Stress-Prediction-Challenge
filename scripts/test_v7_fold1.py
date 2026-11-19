import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v6 import create_features_v6
from src.utils import evaluate_metrics

train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)

target_col = "liquidity_stress_next_30d"
y = train_df[target_col].values

print("Computing base v6 features...")
df_v6 = create_features_v6(train_df, ref_df=full_df)

print("Adding Candidate v7 Features...")
f = lambda c: train_df[c].values.astype(float)
v7_feats = {}

# 1. Peak to Trough Liquidity Collapse
max_bal = np.maximum.reduce([f(f"m{m}_daily_avg_bal") for m in range(1, 7)])
min_recent_bal = np.minimum.reduce([f(f"m{m}_daily_avg_bal") for m in range(1, 4)])
v7_feats["bal_peak_to_recent_min_drop"] = max_bal - min_recent_bal
v7_feats["bal_peak_to_recent_min_ratio"] = (min_recent_bal + 1.0) / (max_bal + 10.0)

# 2. Urgent Month-over-Month Ratios
v7_feats["wdr_val_m1_vs_m2_ratio"] = (f("m1_withdraw_total_value") + 1.0) / (f("m2_withdraw_total_value") + 10.0)
v7_feats["dep_val_m1_vs_m2_ratio"] = (f("m1_deposit_total_value") + 1.0) / (f("m2_deposit_total_value") + 10.0)

# 3. Emergency Single Drain / Lumpiness
v7_feats["m1_emergency_drain_ratio"] = f("m1_withdraw_highest_amount") / (f("m1_daily_avg_bal") + 10.0)
v7_feats["m2_emergency_drain_ratio"] = f("m2_withdraw_highest_amount") / (f("m2_daily_avg_bal") + 10.0)
v7_feats["m1_wdr_lumpiness"] = f("m1_withdraw_highest_amount") / (f("m1_withdraw_total_value") + 10.0)

# 4. Fixed Burden / Bill Pressure relative to Balance
v7_feats["arpu_to_bal_m1_v7"] = f("arpu") / (f("m1_daily_avg_bal") + 10.0)
v7_feats["paybill_to_bal_m1_v7"] = f("m1_paybill_total_value") / (f("m1_daily_avg_bal") + 10.0)

# Filter out any column name that already exists in df_v6
v7_feats = {k: v for k, v in v7_feats.items() if k not in df_v6.columns}

# 5. Consecutive Drawdown Steps
drop_43 = (f("m3_daily_avg_bal") < f("m4_daily_avg_bal"))
drop_32 = (f("m2_daily_avg_bal") < f("m3_daily_avg_bal"))
drop_21 = (f("m1_daily_avg_bal") < f("m2_daily_avg_bal"))
v7_feats["consecutive_bal_drop_steps"] = drop_43.astype(float) + drop_32.astype(float) + drop_21.astype(float)
v7_feats["triple_drop_flag"] = (drop_43 & drop_32 & drop_21).astype(float)

# 6. Categorical crosses
v7_feats["seg_x_earn"] = train_df["segment"].astype(str) + "_" + train_df["earning_pattern"].astype(str)
v7_feats["reg_x_seg"] = train_df["region"].astype(str) + "_" + train_df["segment"].astype(str)

v7_df = pd.DataFrame(v7_feats, index=train_df.index)
full_v7 = pd.concat([df_v6, v7_df], axis=1)

cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
feature_cols = [c for c in full_v7.columns if c not in ("ID", target_col)]
for c in cats:
    full_v7[c] = full_v7[c].astype(str).fillna("missing")

print(f"Total features in v7: {len(feature_cols)}")

# Run Fold 1 Benchmark
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(full_v7, y))

X_tr = full_v7.iloc[trn_idx][feature_cols]
y_tr = y[trn_idx]
X_va = full_v7.iloc[val_idx][feature_cols]
y_va = y[val_idx]

print("\n--- Training CatBoost Fold 1 with Feature Set v7 ---")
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

print(f"Fold 1 CatBoost v7 Result:")
print(f"  Log Loss: {ll:.5f} (Previous v6: 0.22796)")
print(f"  ROC-AUC : {auc:.5f} (Previous v6: 0.92305)")
print(f"  Proxy   : {proxy:.5f} (Previous v6: 0.73934)")
print(f"  Iterations: {cb.get_best_iteration()} ({time.time()-t0:.1f}s)")
