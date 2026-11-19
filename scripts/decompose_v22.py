import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.linear_model import LinearRegression, Ridge
import glob

sub_v22 = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v22_logit_trinity_master.csv')['Target'].values
y_logit = logit(np.clip(sub_v22, 1e-6, 1.0 - 1e-6))

candidates = {
    'v21_temporal': np.load('/home/syed/PhD/Zindigi_Financial_Stress/test_v21_cb_temporal.npy'),
    'v20_parabolic': pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v20_exact_parabolic_optimum_w28.csv')['Target'].values,
    'v19_multicat': np.load('/home/syed/PhD/Zindigi_Financial_Stress/test_v19_cb_multicat_3seed.npy'),
    'v18_grand_neural': np.load('/home/syed/PhD/Zindigi_Financial_Stress/test_v18_grand_neural_meta.npy'),
    'v18_cb_d7': np.load('/home/syed/PhD/Zindigi_Financial_Stress/test_v18_cb_d7.npy'),
    'v12_cb_d6': np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v12/test_cb_d6.npy'),
    'v12_lgb': np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v12/test_lgb.npy'),
    'v12_xgb': np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v12/test_xgb.npy'),
    'v17_champ': pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/submissions/sub_champion_v17_parabolic_optimum_top5.csv')['Target'].values,
    'v9_cb_avg': np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v9/test_cb_avg.npy'),
}

names = list(candidates.keys())
X_logit = np.column_stack([logit(np.clip(candidates[k], 1e-6, 1.0 - 1e-6)) for k in names])

lr = Ridge(alpha=1e-5, positive=True, fit_intercept=True)
lr.fit(X_logit, y_logit)

print("Fit R^2 on logit(v22):", lr.score(X_logit, y_logit))
print("Coefficients:")
for name, c in zip(names, lr.coef_):
    if abs(c) > 0.001:
        print(f"  {name:20s}: {c:8.4f}")
print("Intercept:", lr.intercept_)

# Let's check max absolute difference
pred_probs = expit(lr.predict(X_logit))
print("Max absolute error on probability scale:", np.max(np.abs(pred_probs - sub_v22)))
