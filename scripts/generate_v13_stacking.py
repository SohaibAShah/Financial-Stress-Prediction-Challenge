import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
import json
import hashlib
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
test = pd.read_csv(ROOT / "data/raw/Test.csv")
y_true = train["liquidity_stress_next_30d"].values
test_ids = test["ID"].values

# Load OOFs & Tests
oof_v12_cb_d6 = np.load(ROOT / "oof_v12/oof_cb_d6.npy"); test_v12_cb_d6 = np.load(ROOT / "oof_v12/test_cb_d6.npy")
oof_v12_cb_d5 = np.load(ROOT / "oof_v12/oof_cb_d5.npy"); test_v12_cb_d5 = np.load(ROOT / "oof_v12/test_cb_d5.npy")
oof_v12_lgb   = np.load(ROOT / "oof_v12/oof_lgb.npy");   test_v12_lgb   = np.load(ROOT / "oof_v12/test_lgb.npy")
oof_v12_xgb   = np.load(ROOT / "oof_v12/oof_xgb.npy");   test_v12_xgb   = np.load(ROOT / "oof_v12/test_xgb.npy")
oof_v11_cb_d6 = np.load(ROOT / "oof_v11/oof_cb_d6.npy"); test_v11_cb_d6 = np.load(ROOT / "oof_v11/test_cb_d6.npy")
oof_v10_cb    = np.load(ROOT / "oof_v10/oof_cb_3seed.npy"); test_v10_cb = np.load(ROOT / "oof_v10/test_cb_3seed.npy")
oof_v9_cb     = np.load(ROOT / "oof_v9/oof_cb_avg.npy"); test_v9_cb    = np.load(ROOT / "oof_v9/test_cb_avg.npy")

CLIP = 1e-5
oof_list = [oof_v12_cb_d6, oof_v12_cb_d5, oof_v12_lgb, oof_v12_xgb, oof_v11_cb_d6, oof_v10_cb, oof_v9_cb]
test_list = [test_v12_cb_d6, test_v12_cb_d5, test_v12_lgb, test_v12_xgb, test_v11_cb_d6, test_v10_cb, test_v9_cb]

X_meta_oof = np.column_stack([logit(np.clip(p, CLIP, 1 - CLIP)) for p in oof_list])
X_meta_test = np.column_stack([logit(np.clip(p, CLIP, 1 - CLIP)) for p in test_list])

# Demographics
seg_cats = ["HVC", "LVC", "MVC"]
seg_tr = pd.get_dummies(pd.Categorical(train["segment"], categories=seg_cats), drop_first=True, dtype=float).values
seg_te = pd.get_dummies(pd.Categorical(test["segment"], categories=seg_cats), drop_first=True, dtype=float).values

arpu_tr = (np.log1p(train["arpu"].fillna(train["arpu"].median()).values) - 9.0) / 2.0
arpu_te = (np.log1p(test["arpu"].fillna(train["arpu"].median()).values) - 9.0) / 2.0

act_tr = train["x_90_d_activity_rate"].fillna(0).values
act_te = test["x_90_d_activity_rate"].fillna(0).values

X_tr = np.column_stack([X_meta_oof, seg_tr, arpu_tr, act_tr])
X_te = np.column_stack([X_meta_test, seg_te, arpu_te, act_te])

print("Running 5-Fold Stratified Stacking Meta-Learner (C=0.10)...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y_true))
test_preds = np.zeros(len(test))

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr, y_true)):
    clf = LogisticRegression(C=0.10, max_iter=500, solver="lbfgs")
    clf.fit(X_tr[trn_idx], y_true[trn_idx])
    oof_preds[val_idx] = clf.predict_proba(X_tr[val_idx])[:, 1]
    test_preds += clf.predict_proba(X_te)[:, 1] / 5.0

ll = log_loss(y_true, oof_preds)
auc = roc_auc_score(y_true, oof_preds)
score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc

print(f"\nFinal Stacking Meta-Learner CV:")
print(f"  Log Loss:    {ll:.5f}")
print(f"  ROC-AUC:     {auc:.5f}")
print(f"  Proxy Score: {score:.5f}")

# Export 1: Pure Stacking Meta-Learner
sub_stack_path = ROOT / "submissions/sub_world_breakthrough_v13_stacking_meta.csv"
pd.DataFrame({"ID": test_ids, "Target": test_preds}).to_csv(sub_stack_path, index=False)
print(f"Saved: {sub_stack_path.name}")

# Export 2: Stacking Blend with proven Best LB (6kMxRh6X: 0.739368)
s_best_lb = pd.read_csv(ROOT / "submissions/sub_champion_v12_top250_super_ensemble.csv")["Target"].values
p_blend = 0.75 * test_preds + 0.25 * s_best_lb
sub_blend_path = ROOT / "submissions/sub_world_top3_v13_stacking_blend.csv"
pd.DataFrame({"ID": test_ids, "Target": p_blend}).to_csv(sub_blend_path, index=False)
print(f"Saved: {sub_blend_path.name}")
