import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier

X = np.random.randn(200, 10).astype(np.float32)
y = (X[:, 0] > 0).astype(int)

try:
    clf_xgb = xgb.XGBClassifier(tree_method="hist", device="cuda", n_estimators=10)
    clf_xgb.fit(X, y)
    print("XGBoost CUDA: SUCCESS!")
except Exception as e:
    print("XGBoost CUDA failed:", e)

try:
    clf_cb = CatBoostClassifier(iterations=10, task_type="GPU", verbose=False)
    clf_cb.fit(X, y)
    print("CatBoost GPU: SUCCESS!")
except Exception as e:
    print("CatBoost GPU failed:", e)
