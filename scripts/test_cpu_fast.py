import time
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from src.features import prepare_datasets
from src.utils import evaluate_metrics

train = pd.read_csv("data/raw/Train.csv", nrows=10000)
test = pd.read_csv("data/raw/Test.csv", nrows=2000)
y = train["liquidity_stress_next_30d"]
train_feat, test_feat, cat_cols = prepare_datasets(train, test)
X = train_feat[[c for c in train_feat.columns if c not in ["ID", "liquidity_stress_next_30d"]]].copy()
for col in cat_cols:
    X[col] = X[col].astype("category")

X_tr, y_tr = X.iloc[:8000], y.iloc[:8000]
X_va, y_va = X.iloc[8000:], y.iloc[8000:]

t0 = time.time()
clf = xgb.XGBClassifier(
    tree_method="hist", 
    device="cpu", 
    n_estimators=200, 
    learning_rate=0.08, 
    max_depth=6, 
    n_jobs=2, 
    enable_categorical=True,
    early_stopping_rounds=40,
    eval_metric="logloss"
)
clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
preds = clf.predict_proba(X_va)[:, 1]
loss, auc = evaluate_metrics(y_va, preds)
print(f"XGB CPU finished in {time.time()-t0:.2f}s! LogLoss: {loss:.5f}, ROC-AUC: {auc:.5f}, Best iter: {clf.best_iteration}")

t0 = time.time()
lgb_clf = lgb.LGBMClassifier(
    objective="binary",
    metric="binary_logloss",
    n_estimators=200,
    learning_rate=0.08,
    num_leaves=31,
    max_bin=127,
    n_jobs=2,
    verbose=-1,
    random_state=42
)
lgb_clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
lgb_preds = lgb_clf.predict_proba(X_va)[:, 1]
loss, auc = evaluate_metrics(y_va, lgb_preds)
print(f"LGB CPU finished in {time.time()-t0:.2f}s! LogLoss: {loss:.5f}, ROC-AUC: {auc:.5f}, Best iter: {lgb_clf.best_iteration_}")
