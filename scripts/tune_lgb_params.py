import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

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
    cat_dtype = pd.Categorical(full_df[c] if c in full_df.columns else train_v7[c]).categories
    train_v7[c] = pd.Categorical(train_v7[c], categories=cat_dtype)

X = train_v7[feature_cols]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(skf.split(X, y))

proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc

lgb_configs = [
    {"name": "Baseline (leaves 24, l2 1.0, depth -1)", "num_leaves": 24, "max_depth": -1, "min_child": 50, "reg_lambda": 1.0},
    {"name": "Shallower (leaves 16, max_depth 5, l2 5.0)", "num_leaves": 16, "max_depth": 5, "min_child": 80, "reg_lambda": 5.0},
    {"name": "Regularized (leaves 20, max_depth 5, l2 8.0)", "num_leaves": 20, "max_depth": 5, "min_child": 80, "reg_lambda": 8.0},
    {"name": "High Child (leaves 24, max_depth 6, child 100)", "num_leaves": 24, "max_depth": 6, "min_child": 100, "reg_lambda": 5.0},
]

for cfg in lgb_configs:
    t0 = time.time()
    lls, aucs = [], []
    for trn_idx, val_idx in splits[:2]:
        X_tr, y_tr = X.iloc[trn_idx], y[trn_idx]
        X_va, y_va = X.iloc[val_idx], y[val_idx]
        
        clf = lgb.LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=cfg["num_leaves"],
            max_depth=cfg["max_depth"],
            min_child_samples=cfg["min_child"],
            reg_lambda=cfg["reg_lambda"],
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            random_state=42,
            n_jobs=3,
            verbose=-1
        )
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
        p = clf.predict_proba(X_va)[:, 1]
        ll, auc = evaluate_metrics(y_va, p)
        lls.append(ll); aucs.append(auc)
        
    mean_ll = np.mean(lls)
    mean_auc = np.mean(aucs)
    p_score = proxy(mean_ll, mean_auc)
    print(f"{cfg['name']:48s} -> LogLoss: {mean_ll:.5f} | AUC: {mean_auc:.5f} | Proxy: {p_score:.5f} ({time.time()-t0:.1f}s)")
