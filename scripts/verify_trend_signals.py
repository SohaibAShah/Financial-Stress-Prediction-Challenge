import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y = train['liquidity_stress_next_30d'].values

def analyze_feature(name, series_tr, series_te):
    s_tr = np.nan_to_num(series_tr, nan=0.0, posinf=0.0, neginf=0.0)
    s_te = np.nan_to_num(series_te, nan=0.0, posinf=0.0, neginf=0.0)
    r, p = pearsonr(s_tr, y)
    print(f"{name:40s} | r = {r:+8.5f} (p={p:.2e}) | Tr Mean: {s_tr.mean():.4f} | Te Mean: {s_te.mean():.4f}")

print("Testing variants of balance trajectory:")

# Variant 1: Raw 3m vs 6m
bals_tr = np.column_stack([train[f'm{m}_daily_avg_bal'].fillna(0).values for m in range(1, 7)])
bals_te = np.column_stack([test[f'm{m}_daily_avg_bal'].fillna(0).values for m in range(1, 7)])

m123_tr = np.mean(bals_tr[:, :3], axis=1)
m456_tr = np.mean(bals_tr[:, 3:], axis=1)
m123_te = np.mean(bals_te[:, :3], axis=1)
m456_te = np.mean(bals_te[:, 3:], axis=1)

v1_tr = (m123_tr - m456_tr) / (np.abs(m456_tr) + 1.0)
v1_te = (m123_te - m456_te) / (np.abs(m456_te) + 1.0)
analyze_feature("bal_trend_3m_vs_6m_ratio", v1_tr, v1_te)

# Variant 2: Log-scale trend
log_m123_tr = np.log1p(np.maximum(m123_tr, 0))
log_m456_tr = np.log1p(np.maximum(m456_tr, 0))
log_m123_te = np.log1p(np.maximum(m123_te, 0))
log_m456_te = np.log1p(np.maximum(m456_te, 0))

v2_tr = log_m123_tr - log_m456_tr
v2_te = log_m123_te - log_m456_te
analyze_feature("bal_trend_log_delta_3m_vs_6m", v2_tr, v2_te)

# Variant 3: M1 vs M2-M6 average
m2_6_tr = np.mean(bals_tr[:, 1:], axis=1)
m2_6_te = np.mean(bals_te[:, 1:], axis=1)
v3_tr = (bals_tr[:, 0] - m2_6_tr) / (np.abs(m2_6_tr) + 1.0)
v3_te = (bals_te[:, 0] - m2_6_te) / (np.abs(m2_6_te) + 1.0)
analyze_feature("bal_m1_vs_baseline_ratio", v3_tr, v3_te)

# Variant 4: Inflow trend 3m vs 6m
in_tr = np.column_stack([(train[f'm{m}_deposit_total_value'].fillna(0) + train[f'm{m}_received_total_value'].fillna(0) + train[f'm{m}_transfer_from_bank_total_value'].fillna(0)).values for m in range(1, 7)])
in_te = np.column_stack([(test[f'm{m}_deposit_total_value'].fillna(0) + test[f'm{m}_received_total_value'].fillna(0) + test[f'm{m}_transfer_from_bank_total_value'].fillna(0)).values for m in range(1, 7)])

in_m123_tr = np.mean(in_tr[:, :3], axis=1)
in_m456_tr = np.mean(in_tr[:, 3:], axis=1)
in_m123_te = np.mean(in_te[:, :3], axis=1)
in_m456_te = np.mean(in_te[:, 3:], axis=1)

v4_tr = (in_m123_tr - in_m456_tr) / (np.abs(in_m456_tr) + 1.0)
v4_te = (in_m123_te - in_m456_te) / (np.abs(in_m456_te) + 1.0)
analyze_feature("inflow_trend_3m_vs_6m_ratio", v4_tr, v4_te)
