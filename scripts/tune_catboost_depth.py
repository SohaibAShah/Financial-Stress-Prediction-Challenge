import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path
import time
import sys

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
sys.path.insert(0, str(ROOT))
train = pd.read_csv(ROOT / "data/raw/Train.csv")
from src.features_v10 import create_features_v10

df_feats = create_features_v10(train)
drop_cols = ["ID", "liquidity_stress_next_30d"]
feature_cols = [c for c in df_feats.columns if c not in drop_cols]
cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]

X = df_feats[feature_cols].copy()
for c in cats:
    X[c] = X[c].astype(str).fillna("missing")
y = train["liquidity_stress_next_30d"].values

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X, y))
X_tr, y_tr = X.iloc[trn_idx], y[trn_idx]
X_va, y_va = X.iloc[val_idx], y[val_idx]

for depth in [4, 5, 6, 7]:
    for l2 in [4.0, 8.0, 16.0]:
        t0 = time.time()
        cb = CatBoostClassifier(
            iterations=1500,
            learning_rate=0.035,
            depth=depth,
            l2_leaf_reg=l2,
            subsample=0.8,
            loss_function="Logloss",
            eval_metric="Logloss",
            early_stopping_rounds=80,
            random_seed=42,
            thread_count=4,
            verbose=False
        )
        cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cats, use_best_model=True)
        pred = cb.predict_proba(X_va)[:, 1]
        ll = log_loss(y_va, pred)
        auc = roc_auc_score(y_va, pred)
        proxy = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
        print(f"Depth {depth} | L2 {l2:4.1f} | BestIter {cb.get_best_iteration():4d} | LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy: {proxy:.5f} ({time.time()-t0:.1f}s)")
