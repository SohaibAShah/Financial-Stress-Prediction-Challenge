import glob
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

df = pd.read_csv('data/raw/Train.csv', usecols=['liquidity_stress_next_30d'])
y = df['liquidity_stress_next_30d'].values

def comp_score(y_true, y_pred):
    ll = log_loss(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    return score, ll, auc

oofs = sorted(glob.glob('oof*.npy'))
results = []
for f in oofs:
    arr = np.load(f)
    s, ll, a = comp_score(y, arr)
    results.append((s, ll, a, f))

results.sort(key=lambda x: -x[0])
print(f"=== OOF MODEL RANKINGS ({len(results)} Models) ===")
print(f"{'Score':>8} | {'LogLoss':>8} | {'ROC-AUC':>8} | {'Model'}")
print("-" * 65)
for s, ll, a, f in results:
    print(f"{s:8.5f} | {ll:8.5f} | {a:8.5f} | {f}")
