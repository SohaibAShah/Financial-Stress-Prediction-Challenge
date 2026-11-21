import catboost as cb
import numpy as np

X = np.random.randn(1000, 10)
y = np.random.randint(0, 2, 1000)
try:
    m = cb.CatBoostClassifier(iterations=20, task_type='GPU', verbose=0)
    m.fit(X, y)
    print("CatBoost GPU SUCCESS!")
except Exception as e:
    print("CatBoost GPU Error:", e)
