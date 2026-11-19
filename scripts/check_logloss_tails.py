import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
y_true = train["liquidity_stress_next_30d"].values

oof_d6 = np.load(ROOT / "oof_v11/oof_cb_d6.npy")
oof_d5 = np.load(ROOT / "oof_v11/oof_cb_d5.npy")
oof_v10 = np.load(ROOT / "oof_v10/oof_cb_3seed.npy")
oof_v9 = np.load(ROOT / "oof_v9/oof_cb_avg.npy")

print("Checking OOF errors and tail penalties:")
for name, p in [("v11_cb_d6", oof_d6), ("v11_cb_d5", oof_d5), ("v10_cb_3seed", oof_v10)]:
    # Individual loss
    ll_per_sample = -(y_true * np.log(np.clip(p, 1e-15, 1-1e-15)) + (1 - y_true) * np.log(np.clip(1 - p, 1e-15, 1-1e-15)))
    worst_100_loss = np.sort(ll_per_sample)[::-1][:100].sum() / len(y_true)
    total_ll = ll_per_sample.mean()
    print(f"  {name:15s}: Total LogLoss = {total_ll:.5f} | Top 100 Worst Samples contribute = {worst_100_loss:.5f} ({worst_100_loss/total_ll*100:.1f}%)")
    
    # Clip thresholds test
    for clip_val in [1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]:
        p_clipped = np.clip(p, clip_val, 1 - clip_val)
        print(f"    clip={clip_val:6.4f} -> LogLoss: {log_loss(y_true, p_clipped):.5f}")
