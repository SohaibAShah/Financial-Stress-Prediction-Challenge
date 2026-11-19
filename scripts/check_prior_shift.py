import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from scipy.special import logit, expit

train = pd.read_csv("/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv")
y_true = train["liquidity_stress_next_30d"].values

# Simulated true prior p = 0.1500
# Suppose predictions are slightly biased to mean 0.1532 vs mean 0.1500
oof_m = np.load("/home/syed/PhD/Zindigi_Financial_Stress/oof_v10/oof_cb_3seed.npy")
print(f"OOF raw mean: {oof_m.mean():.5f}, true mean: {y_true.mean():.5f}")

# Prior shift formula: logit(p_adj) = logit(p) - logit(p_mean) + logit(target_mean)
for target_mean in [0.145, 0.148, 0.149, 0.1500, 0.151, 0.152, 0.1532]:
    shift = logit(target_mean) - logit(oof_m.mean())
    p_adj = expit(logit(oof_m) + shift)
    print(f"Target mean: {target_mean:.4f} -> LogLoss: {log_loss(y_true, p_adj):.6f}")
