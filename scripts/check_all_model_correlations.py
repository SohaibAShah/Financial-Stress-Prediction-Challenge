import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

# Check what oof_champ is
oof_neural = np.load(ROOT / 'oof_v18_grand_neural_meta.npy')
oof_v19 = np.load(ROOT / 'oof_v19_cb_multicat_3seed.npy')
oof_v24_cb = np.load(ROOT / 'oof_v24_te_catboost.npy')

oof_v24_lgb = np.load(ROOT / 'oof_v24_te_lgb.npy')
oof_v24_xgb = np.load(ROOT / 'oof_v24_te_xgb.npy')

print("Neural shape:", oof_neural.shape)
print("V19 CB shape:", oof_v19.shape)
print("V24 CB shape:", oof_v24_cb.shape)
print("V24 LGB shape:", oof_v24_lgb.shape)
print("V24 XGB shape:", oof_v24_xgb.shape)

# Let's check correlations between all these models
models = {
    'Neural': oof_neural,
    'V19_CB': oof_v19,
    'V24_CB': oof_v24_cb,
    'V24_LGB': oof_v24_lgb,
    'V24_XGB': oof_v24_xgb,
}

df_m = pd.DataFrame(models)
print("\nCorrelation matrix between OOF models:")
print(df_m.corr().round(4))
