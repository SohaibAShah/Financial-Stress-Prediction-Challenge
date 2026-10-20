import time
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from src.features import prepare_datasets
from src.utils import evaluate_metrics

train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")
y = train["liquidity_stress_next_30d"].copy()
train_feat, test_feat, cat_cols = prepare_datasets(train, test)

feature_cols = [c for c in train_feat.columns if c not in ["ID", "liquidity_stress_next_30d"]]
X = train_feat[feature_cols].copy()

t0 = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[trn_idx], y.iloc[trn_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    lgb_model = lgb.LGBMClassifier(
        objective='binary',
        metric='binary_logloss',
        learning_rate=0.04,
        num_leaves=31,
        max_depth=-1,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=1,
        min_child_samples=30,
        n_estimators=500,
        random_state=42,
        verbose=-1,
        n_jobs=2
    )
    lgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)]
    )
    preds = lgb_model.predict_proba(X_va)[:, 1]
    loss, auc = evaluate_metrics(y_va, preds)
    print(f"LGB Fold 1 finished in {time.time()-t0:.2f}s! LogLoss: {loss:.5f}, ROC-AUC: {auc:.5f}, Best iter: {lgb_model.best_iteration_}", flush=True)
    break
