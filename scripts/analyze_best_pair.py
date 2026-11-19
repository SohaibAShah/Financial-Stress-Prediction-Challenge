import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s_v456 = pd.read_csv(ROOT / "submissions/sub_grand_v456_super_ensemble.csv")["Target"].values
s_v7 = pd.read_csv(ROOT / "submissions/sub_ultimate_v7_multiseed_super_ensemble.csv")["Target"].values
s_v234 = pd.read_csv(ROOT / "submissions/sub_ensemble_multi_generation_v234.csv")["Target"].values

print(f"Correlation (v456 vs v7 multi-seed): {np.corrcoef(s_v456, s_v7)[0, 1]:.5f}")
print(f"Correlation (v456 vs v234):           {np.corrcoef(s_v456, s_v234)[0, 1]:.5f}")
print(f"Correlation (v7 vs v234):             {np.corrcoef(s_v7, s_v234)[0, 1]:.5f}")

# Check on Train OOF
train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
y = train_df["liquidity_stress_next_30d"].values

# Load OOFs of v456 and v7
# Reconstruct OOF v456:
oof_v4_cb = np.load(ROOT / "oof_v4/oof_cb.npy")
oof_v5_cb = np.load(ROOT / "oof_v5/oof_cb.npy")
oof_v6_cb = np.load(ROOT / "oof_v6/oof_cb.npy")
oof_v6_lgb = np.load(ROOT / "oof_v6/oof_lgb.npy")
oof_v456 = 0.1843 * oof_v4_cb + 0.1953 * oof_v5_cb + 0.5206 * oof_v6_cb + 0.0998 * oof_v6_lgb

# Reconstruct OOF v7:
oof_v7_cb_multi = np.load(ROOT / "oof_v7/oof_cb_avg.npy")
oof_v7_lgb = np.load(ROOT / "oof_v7/oof_lgb.npy")
oof_v7 = 0.1057 * oof_v4_cb + 0.1491 * oof_v5_cb + 0.0840 * oof_v6_cb + 0.6208 * oof_v7_cb_multi + 0.0403 * oof_v7_lgb

from sklearn.metrics import log_loss, roc_auc_score
proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc

for name, oof in [("v456 (Rank 15)", oof_v456), ("v7 multi-seed", oof_v7)]:
    ll = log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15))
    auc = roc_auc_score(y, oof)
    print(f"\n{name} OOF -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy: {proxy(ll, auc):.5f}")

# Test blends of v456 and v7
print("\n--- Blends of v456 and v7 ---")
for alpha in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]:
    blend = alpha * oof_v456 + (1 - alpha) * oof_v7
    ll = log_loss(y, np.clip(blend, 1e-15, 1 - 1e-15))
    auc = roc_auc_score(y, blend)
    p = proxy(ll, auc)
    print(f"  alpha {alpha:.1f} (v456) + {1-alpha:.1f} (v7) -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy: {p:.5f}")
