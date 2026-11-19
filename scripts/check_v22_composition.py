import numpy as np
import pandas as pd
import glob
from scipy.special import logit

sub_v22 = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values

print("Comparing sub_champion_v22 against test predictions:")
test_files = [
    'test_v18_cb_d7.npy',
    'test_v18_grand_neural_meta.npy',
    'test_v18_xgb_gpu.npy',
    'test_v19_cb_multicat_3seed.npy',
    'test_v21_cb_temporal.npy',
    'test_v24_te_catboost.npy',
    'oof_v25/test_cb_d5.npy',
    'oof_v25/test_cb_d6.npy',
    'oof_v12/test_cb_d5.npy',
    'oof_v12/test_cb_d6.npy',
    'oof_v12/test_lgb.npy',
    'oof_v12/test_xgb.npy',
    'oof_v11/test_cb_d6.npy',
    'oof_v10/test_cb_3seed.npy',
    'oof_v9/test_cb_avg.npy',
]

for f in test_files:
    try:
        arr = np.load(f'/home/syed/PhD/Zindigi_Financial_Stress/{f}')
        corr = np.corrcoef(sub_v22, arr)[0, 1]
        print(f"  {f:35s} | corr: {corr:.6f}")
    except Exception as e:
        print(f"  {f:35s} | error: {e}")
