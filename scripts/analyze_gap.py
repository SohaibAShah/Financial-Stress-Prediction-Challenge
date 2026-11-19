from scipy.optimize import minimize
import numpy as np

# Zindi Score: 0.6 * (1 - LL / 0.595) + 0.4 * AUC
# AliHezaveh: LL = 0.22375763, AUC = 0.925180343 -> Score = 0.74443419
# Our PB (XRGMMqBM): LL = 0.226938332, AUC = 0.922899636 -> Score = 0.740314477

sc_ali = 0.6 * (1.0 - 0.22375763 / 0.595) + 0.4 * 0.925180343
sc_us = 0.6 * (1.0 - 0.226938332 / 0.595) + 0.4 * 0.922899636
gap = sc_ali - sc_us

print(f"World #1: {sc_ali:.8f}")
print(f"Our PB  : {sc_us:.8f}")
print(f"Gap     : {gap:.8f}")

# What if AUC stays at 0.9229, what LL reaches 0.7444?
# 0.6 * (1 - LL / 0.595) + 0.4 * 0.9229 = 0.744434
# 0.6 * (1 - LL / 0.595) = 0.744434 - 0.36916 = 0.375274
# 1 - LL / 0.595 = 0.625456 -> LL / 0.595 = 0.374544 -> LL = 0.22285
ll_target_same_auc = 0.595 * (1.0 - (sc_ali - 0.4 * 0.9229) / 0.6)
print(f"Required LL if AUC is unchanged (0.9229): {ll_target_same_auc:.5f}")

# What if LL stays at 0.2269, what AUC reaches 0.7444?
# 0.4 * AUC = 0.744434 - 0.6 * (1 - 0.2269 / 0.595) = 0.744434 - 0.37119 = 0.37324
auc_target_same_ll = (sc_ali - 0.6 * (1.0 - 0.226938 / 0.595)) / 0.4
print(f"Required AUC if LL is unchanged (0.2269): {auc_target_same_ll:.5f}")
