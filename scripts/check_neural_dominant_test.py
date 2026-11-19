import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

test_neural = np.load(ROOT / 'test_v18_grand_neural_meta.npy')
test_v19 = np.load(ROOT / 'test_v19_cb_multicat_3seed.npy')
test_v24_cb = np.load(ROOT / 'test_v24_te_catboost.npy')

# Our current public LB records:
sub_6040 = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values # XtV4VAP8: 0.740325099
sub_6535 = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6535.csv')['Target'].values # fsWJkNRd: 0.740324712

def match_prior(p, target_mean=0.15235):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# New Neural-Dominant Ensemble (59% Neural, 31.5% V19, 9.5% V24)
z_neu = logit(np.clip(test_neural, 1e-6, 1.0 - 1e-6))
z_v19 = logit(np.clip(test_v19, 1e-6, 1.0 - 1e-6))
z_v24 = logit(np.clip(test_v24_cb, 1e-6, 1.0 - 1e-6))

z_neural_dominant = 0.59 * z_neu + 0.315 * z_v19 + 0.095 * z_v24
p_neural_dominant = match_prior(expit(1.05058 * z_neural_dominant), 0.15235)

print("Correlation with current #1 (XtV4VAP8):", np.corrcoef(p_neural_dominant, sub_6040)[0, 1])
print("Mean:", p_neural_dominant.mean())
print("Min:", p_neural_dominant.min())
print("Max:", p_neural_dominant.max())
