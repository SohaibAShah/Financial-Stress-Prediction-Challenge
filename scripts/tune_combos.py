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

train_v7 = create_features_v7(train_df, ref_df=full_df)

cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
feature_cols = [c for c in train_v7.columns if c not in ("ID", target_col)]
for c in cats:
    train_v7[c] = train_v7[c].astype(str).fillna("missing")

X = train_v7[feature_cols]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(skf.split(X, y))

proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc

combos = [
    {"name": "l2=8.0, depth=6, subsample=0.8", "depth": 6, "l2": 8.0, "subsample": 0.8},
    {"name": "l2=10.0, depth=6, subsample=0.8", "depth": 6, "l2": 10.0, "subsample": 0.8},
    {"name": "l2=8.0, depth=5, subsample=0.8", "depth": 5, "l2": 8.0, "subsample": 0.8},
    {"name": "l2=10.0, depth=5, subsample=0.8", "depth": 5, "l2": 10.0, "subsample": 0.8},
    {"name": "l2=12.0, depth=6, subsample=0.85", "depth": 6, "l2": 12.0, "subsample": 0.85},
]

for cfg in combos:
    t0 = time.time()
    lls, aucs = [], []
    for trn_idx, val_idx in splits[:2]:
        X_tr, y_tr = X.iloc[trn_idx], y[trn_idx]
        X_va, y_va = X.iloc[val_idx], y[val_idx]
        
        cb = CatBoostClassifier(
            iterations=1500,
            learning_rate=0.035,
            depth=cfg["depth"],
            l2_leaf_reg=cfg["l2"],
            subsample=cfg["subsample"],
            loss_function="Logloss",
            eval_metric="Logloss",
            early_stopping_rounds=80,
            random_seed=42,
            thread_count=3,
            verbose=False
        )
        cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cats, use_best_model=True)
        p = cb.predict_proba(X_va)[:, 1]
        ll, auc = evaluate_metrics(y_va, p)
        lls.append(ll); aucs.append(auc)
        
    mean_ll = np.mean(lls)
    mean_auc = np.mean(aucs)
    p_score = proxy(mean_ll, mean_auc)
    print(f"{cfg['name']:36s} -> LogLoss: {mean_ll:.5f} | AUC: {mean_auc:.5f} | Proxy: {p_score:.5f} ({time.time()-t0:.1f}s)")
