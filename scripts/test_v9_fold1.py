import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v7 import create_features_v7
from src.utils import evaluate_metrics

train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)

target_col = "liquidity_stress_next_30d"
y = train_df[target_col].values

print("Creating base v7 features...")
df_v7 = create_features_v7(train_df, ref_df=full_df)

f = lambda c: train_df[c].values.astype(float)
v9_feats = {}

# 1. Living expenses (Merchant + Paybill)
for m in range(1, 7):
    exp = f(f"m{m}_merchantpay_total_value") + f(f"m{m}_paybill_total_value")
    bal = f(f"m{m}_daily_avg_bal")
    v9_feats[f"living_exp_to_bal_m{m}"] = exp / (bal + 10.0)
    v9_feats[f"living_exp_m{m}"] = exp

recent_exp = v9_feats["living_exp_m1"] + v9_feats["living_exp_m2"] + v9_feats["living_exp_m3"]
prior_exp = v9_feats["living_exp_m4"] + v9_feats["living_exp_m5"] + v9_feats["living_exp_m6"]

v9_feats["living_exp_recent_vs_prior_ratio"] = (recent_exp + 1.0) / (prior_exp + 10.0)
recent_bal = (f("m1_daily_avg_bal") + f("m2_daily_avg_bal") + f("m3_daily_avg_bal")) / 3.0
v9_feats["recent_exp_to_recent_bal_ratio"] = (recent_exp / 3.0) / (recent_bal + 10.0)

# 2. P2P Safety Net Depletion
p2p_sent_recent = sum(f(f"m{m}_mm_send_total_value") for m in [1, 2, 3])
p2p_recv_recent = sum(f(f"m{m}_received_total_value") for m in [1, 2, 3])
v9_feats["p2p_net_outflow_recent"] = p2p_sent_recent - p2p_recv_recent
v9_feats["p2p_send_over_recv_recent"] = (p2p_sent_recent + 1.0) / (p2p_recv_recent + 10.0)

# Filter out duplicate columns
v9_feats = {k: v for k, v in v9_feats.items() if k not in df_v7.columns}
v9_df = pd.DataFrame(v9_feats, index=train_df.index)
full_v9 = pd.concat([df_v7, v9_df], axis=1)

cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
feature_cols = [c for c in full_v9.columns if c not in ("ID", target_col)]
for c in cats:
    full_v9[c] = full_v9[c].astype(str).fillna("missing")

print(f"Total features in v9: {len(feature_cols)}")

# Run Fold 1 Benchmark with optimal depth=5, l2=8.0
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(full_v9, y))

X_tr = full_v9.iloc[trn_idx][feature_cols]
y_tr = y[trn_idx]
X_va = full_v9.iloc[val_idx][feature_cols]
y_va = y[val_idx]

print("\n--- Training CatBoost (depth=5, l2=8.0, subsample=0.8) on Feature Set v9 ---")
t0 = time.time()
cb = CatBoostClassifier(
    iterations=1600,
    learning_rate=0.035,
    depth=5,
    l2_leaf_reg=8.0,
    subsample=0.8,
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

print(f"\nFold 1 Result on Feature Set v9:")
print(f"  Log Loss: {ll:.5f} (Previous v7 reg: 0.22705)")
print(f"  ROC-AUC : {auc:.5f} (Previous v7 reg: 0.92416)")
print(f"  Proxy   : {proxy:.5f} (Previous v7 reg: 0.74071)")
print(f"  Iterations: {cb.get_best_iteration()} ({time.time()-t0:.1f}s)")
