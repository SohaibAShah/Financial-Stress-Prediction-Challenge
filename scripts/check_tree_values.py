import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, log_loss

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

# Check tree structure on a simple feature
val = train['m1_daily_avg_bal'].values.reshape(-1, 1)
clf = DecisionTreeClassifier(max_depth=1)
clf.fit(val, y)
print("Tree value shape:", clf.tree_.value.shape)
print("Root:", clf.tree_.value[0])
print("Left:", clf.tree_.value[1])
print("Right:", clf.tree_.value[2])
