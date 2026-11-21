import xgboost as xgb
import numpy as np

X = np.random.randn(1000, 10)
y = np.random.randint(0, 2, 1000)
try:
    m = xgb.XGBClassifier(n_estimators=20, device='cuda', tree_method='hist')
    m.fit(X, y)
    print("XGBoost GPU SUCCESS!")
except Exception as e:
    print("XGBoost GPU Error:", e)
