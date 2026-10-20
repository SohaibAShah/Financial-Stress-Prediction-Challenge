import time
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from src.features import prepare_datasets
from src.utils import evaluate_metrics

train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")
y = train["liquidity_stress_next_30d"].copy()
train_feat, test_feat, cat_cols = prepare_datasets(train, test)

feature_cols = [c for c in train_feat.columns if c not in ["ID", "liquidity_stress_next_30d"]]
X = train_feat[feature_cols].copy()

for col in cat_cols:
    X[col] = X[col].astype(str)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[trn_idx], y.iloc[trn_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    t0 = time.time()
    cb = CatBoostClassifier(
        iterations=350,
        learning_rate=0.06,
        depth=6,
        loss_function='Logloss',
        eval_metric='Logloss',
        random_seed=42,
        early_stopping_rounds=40,
        verbose=False,
        thread_count=2
    )
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cat_cols, use_best_model=True)
    preds = cb.predict_proba(X_va)[:, 1]
    loss, auc = evaluate_metrics(y_va, preds)
    print(f"CatBoost Fold 1 finished in {time.time()-t0:.2f}s! LogLoss: {loss:.5f}, ROC-AUC: {auc:.5f}, Best iter: {cb.get_best_iteration()}", flush=True)
    break
