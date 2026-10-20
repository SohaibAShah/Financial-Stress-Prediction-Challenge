import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.optimize import minimize
from src.utils import evaluate_metrics

train = pd.read_csv("data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values

oof_lr = np.load("oof/oof_lr.npy")
oof_lgb = np.load("oof/oof_lgb.npy")
oof_xgb = np.load("oof/oof_xgb.npy")
oof_cb = np.load("oof/oof_cb.npy")

print(f"Dataset size: {len(y)}, Base positive rate: {y.mean():.4f}")
print("Individual Model OOF Metrics:")
for name, p in [("Baseline LogReg", oof_lr), ("LightGBM", oof_lgb), ("XGBoost", oof_xgb), ("CatBoost", oof_cb)]:
    loss, auc = evaluate_metrics(y, p)
    print(f"  {name:16s} -> LogLoss: {loss:.5f} | ROC-AUC: {auc:.5f} | Pred Mean: {p.mean():.4f}")

# Grid search across weights
best_loss = 1e5
best_w = None
best_auc = 0.0

for w_lgb in np.linspace(0.4, 0.8, 41):
    for w_cb in np.linspace(0.1, 0.5, 41):
        w_xgb = 1.0 - w_lgb - w_cb
        if w_xgb < 0:
            continue
        p = w_lgb * oof_lgb + w_xgb * oof_xgb + w_cb * oof_cb
        loss, auc = evaluate_metrics(y, p)
        if loss < best_loss:
            best_loss = loss
            best_auc = auc
            best_w = (w_lgb, w_xgb, w_cb)

print("\nGrid Search Optimal Blend for LogLoss:")
print(f"  Weights (LGB, XGB, CB): ({best_w[0]:.3f}, {best_w[1]:.3f}, {best_w[2]:.3f})")
print(f"  LogLoss: {best_loss:.5f} | ROC-AUC: {best_auc:.5f}")

# Grid search for combined metric: (0.6 * normalized_logloss + 0.4 * normalized_auc) or highest AUC
best_auc_score = 0.0
best_auc_w = None
for w_lgb in np.linspace(0.3, 0.7, 41):
    for w_cb in np.linspace(0.1, 0.5, 41):
        w_xgb = 1.0 - w_lgb - w_cb
        if w_xgb < 0:
            continue
        p = w_lgb * oof_lgb + w_xgb * oof_xgb + w_cb * oof_cb
        loss, auc = evaluate_metrics(y, p)
        if auc > best_auc_score:
            best_auc_score = auc
            best_auc_w = (w_lgb, w_xgb, w_cb)
            best_auc_loss = loss

print("\nGrid Search Optimal Blend for ROC-AUC:")
print(f"  Weights (LGB, XGB, CB): ({best_auc_w[0]:.3f}, {best_auc_w[1]:.3f}, {best_auc_w[2]:.3f})")
print(f"  LogLoss: {best_auc_loss:.5f} | ROC-AUC: {best_auc_score:.5f}")
