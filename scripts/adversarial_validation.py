"""Adversarial Validation Pipeline.
Tests whether a classifier can distinguish between Train (label 0) and Test (label 1).
If AUC ~ 0.50, Train and Test distributions are identical (safe from covariate shift).
If AUC > 0.70, identifies leaking features that cause private leaderboard shakeup.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_v7 import create_features_v7

train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)

print("Computing Feature Set v7 for Train and Test...")
train_v7 = create_features_v7(train_df, ref_df=full_df)
test_v7 = create_features_v7(test_df, ref_df=full_df)

# Label: 0 for train, 1 for test
train_v7["is_test"] = 0
test_v7["is_test"] = 1

combined = pd.concat([train_v7, test_v7], axis=0, ignore_index=True)
y_adv = combined["is_test"].values

ignore_cols = ["ID", "liquidity_stress_next_30d", "is_test"]
features = [c for c in combined.columns if c not in ignore_cols]
cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]

X_adv = combined[features].copy()
for c in cats:
    cat_dtype = pd.Categorical(full_df[c] if c in full_df.columns else X_adv[c]).categories
    X_adv[c] = pd.Categorical(X_adv[c], categories=cat_dtype)

print(f"\nRunning 3-Fold Adversarial Validation on {len(features)} features across {len(combined)} rows...")
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
oof_adv = np.zeros(len(y_adv))

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_adv, y_adv)):
    clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.7,
        random_state=42 + fold,
        n_jobs=4,
        verbose=-1
    )
    clf.fit(X_adv.iloc[trn_idx], y_adv[trn_idx])
    pred = clf.predict_proba(X_adv.iloc[val_idx])[:, 1]
    oof_adv[val_idx] = pred
    auc_f = roc_auc_score(y_adv[val_idx], pred)
    print(f"  Fold {fold + 1} Adversarial AUC: {auc_f:.4f}")

total_auc = roc_auc_score(y_adv, oof_adv)
print("=" * 60)
print(f" TOTAL ADVERSARIAL AUC: {total_auc:.4f}")
print("=" * 60)

if total_auc < 0.55:
    print(">> EXCELLENT: Train and Test distributions are virtually indistinguishable.")
    print(">> The model will generalize robustly to the private leaderboard.")
elif total_auc < 0.65:
    print(">> GOOD: Mild difference between Train and Test, typical for random splits.")
else:
    print(">> WARNING: Train and Test have significant covariate shift! Identifying top shift features...")
    clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=4, verbose=-1)
    clf.fit(X_adv, y_adv)
    imp = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
    print("Top 15 Leaking / Drifting Features:")
    print(imp.head(15))
