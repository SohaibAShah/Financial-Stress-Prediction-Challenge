import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score, log_loss

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: train[c].fillna(0).values.astype(float)

df_feats = pd.DataFrame()
for m in range(1, 7):
    df_feats[f'bal_m{m}'] = f(f'm{m}_daily_avg_bal')
    df_feats[f'in_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in in_ch)
    df_feats[f'out_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in out_ch)
    df_feats[f'net_m{m}'] = df_feats[f'in_m{m}'] - df_feats[f'out_m{m}']
    df_feats[f'burn_m{m}'] = (df_feats[f'out_m{m}'] + 1.0) / (df_feats[f'in_m{m}'] + 1.0)
    df_feats[f'runway_m{m}'] = (df_feats[f'bal_m{m}'] + 1.0) / (df_feats[f'out_m{m}'] + 1.0)

df_feats['in_rec3'] = (df_feats['in_m1'] + df_feats['in_m2'] + df_feats['in_m3']) / 3.0
df_feats['out_rec3'] = (df_feats['out_m1'] + df_feats['out_m2'] + df_feats['out_m3']) / 3.0
df_feats['net_rec3'] = df_feats['in_rec3'] - df_feats['out_rec3']
df_feats['burn_rec3'] = (df_feats['out_rec3'] + 1.0) / (df_feats['in_rec3'] + 1.0)
df_feats['runway_rec3'] = (df_feats['bal_m1'] + 1.0) / (df_feats['out_rec3'] + 1.0)

df_feats['in_old3'] = (df_feats['in_m4'] + df_feats['in_m5'] + df_feats['in_m6']) / 3.0
df_feats['out_old3'] = (df_feats['out_m4'] + df_feats['out_m5'] + df_feats['out_m6']) / 3.0
df_feats['bal_ratio_1_6'] = (df_feats['bal_m1'] + 1.0) / (df_feats['bal_m6'] + 1.0)
df_feats['in_ratio_rec_old'] = (df_feats['in_rec3'] + 1.0) / (df_feats['in_old3'] + 1.0)
df_feats['out_ratio_rec_old'] = (df_feats['out_rec3'] + 1.0) / (df_feats['out_old3'] + 1.0)

dt3 = DecisionTreeClassifier(max_depth=3, random_state=42)
dt3.fit(df_feats, y)
print("=== Depth 3 Decision Tree Rules ===")
print(export_text(dt3, feature_names=list(df_feats.columns)))

p3 = dt3.predict_proba(df_feats)[:, 1]
print(f"Depth 3 Tree: AUC={roc_auc_score(y, p3):.4f}, LogLoss={log_loss(y, p3):.4f}")

dt4 = DecisionTreeClassifier(max_depth=4, random_state=42)
dt4.fit(df_feats, y)
p4 = dt4.predict_proba(df_feats)[:, 1]
print(f"Depth 4 Tree: AUC={roc_auc_score(y, p4):.4f}, LogLoss={log_loss(y, p4):.4f}")
