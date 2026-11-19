import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score

train = pd.read_csv("data/raw/Train.csv")
target = "liquidity_stress_next_30d"
y = train[target].values

# Form combinations
train["seg_earn"] = train["segment"].astype(str) + "_" + train["earning_pattern"].astype(str)
train["reg_seg"] = train["region"].astype(str) + "_" + train["segment"].astype(str)
train["reg_earn"] = train["region"].astype(str) + "_" + train["earning_pattern"].astype(str)

cats = ["seg_earn", "reg_seg", "reg_earn"]

# Check out-of-fold target encoding
oof_te = {c: np.zeros(len(train)) for c in cats}
global_mean = y.mean()
smoothing = 20.0

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr, va in skf.split(train, y):
    for c in cats:
        counts = train.iloc[tr].groupby(c)[target].count()
        sums = train.iloc[tr].groupby(c)[target].sum()
        # Smoothed empirical Bayes estimate
        te = (sums + smoothing * global_mean) / (counts + smoothing)
        oof_te[c][va] = train.iloc[va][c].map(te).fillna(global_mean).values

print("--- OUT-OF-FOLD TARGET ENCODING PERFORMANCE ---")
for c in cats:
    ll = log_loss(y, np.clip(oof_te[c], 1e-15, 1 - 1e-15))
    auc = roc_auc_score(y, oof_te[c])
    corr = np.corrcoef(oof_te[c], y)[0, 1]
    print(f"  {c:15s} -> Corr: {corr:+.4f} | AUC: {auc:.4f} | LogLoss: {ll:.4f}")
