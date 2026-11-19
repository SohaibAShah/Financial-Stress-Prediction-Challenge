import sys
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

# Create interaction strings
interactions = {
    "te_seg_earn": train_df["segment"].astype(str) + "_" + train_df["earning_pattern"].astype(str),
    "te_reg_seg": train_df["region"].astype(str) + "_" + train_df["segment"].astype(str),
    "te_reg_earn": train_df["region"].astype(str) + "_" + train_df["earning_pattern"].astype(str),
    "te_phone_seg": train_df["smartphone"].astype(str) + "_" + train_df["segment"].astype(str),
    "te_gender_earn": train_df["gender"].astype(str) + "_" + train_df["earning_pattern"].astype(str)
}

# Run 5-Fold Stratified CV with OOF Target Encoding inside each fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
global_mean = y.mean()
smoothing = 25.0

te_oofs = {k: np.zeros(len(y)) for k in interactions}

for trn_idx, val_idx in skf.split(train_df, y):
    y_tr = y[trn_idx]
    for col_name, s in interactions.items():
        s_tr = s.iloc[trn_idx]
        counts = s_tr.groupby(s_tr).count()
        sums = pd.Series(y_tr, index=s_tr.index).groupby(s_tr).sum()
        enc_map = (sums + smoothing * global_mean) / (counts + smoothing)
        te_oofs[col_name][val_idx] = s.iloc[val_idx].map(enc_map).fillna(global_mean).values

print("\n--- OOF Target Encoding Features Evaluated Against Target ---")
for col_name in interactions:
    corr = np.corrcoef(te_oofs[col_name], y)[0, 1]
    print(f"  {col_name:18s} -> Corr: {corr:+.5f}")

# Add TE features to v7 dataframe
for col_name, arr in te_oofs.items():
    df_v7[col_name] = arr

cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
feature_cols = [c for c in df_v7.columns if c not in ("ID", target_col)]
for c in cats:
    df_v7[c] = df_v7[c].astype(str).fillna("missing")

print(f"\nTotal modeling features with TE: {len(feature_cols)}")

# Test Fold 1 with CatBoost
trn_idx, val_idx = next(skf.split(df_v7, y))
X_tr = df_v7.iloc[trn_idx][feature_cols]
y_tr = y[trn_idx]
X_va = df_v7.iloc[val_idx][feature_cols]
y_va = y[val_idx]

print("\n--- Training CatBoost Fold 1 with v8 (v7 + OOF Target Encoding) ---")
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

print(f"\nFold 1 CatBoost v8 Result:")
print(f"  Log Loss: {ll:.5f} (Previous v7: 0.22740)")
print(f"  ROC-AUC : {auc:.5f} (Previous v7: 0.92276)")
print(f"  Proxy   : {proxy:.5f} (Previous v7: 0.73979)")
print(f"  Iterations: {cb.get_best_iteration()}")
