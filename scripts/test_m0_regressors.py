import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import r2_score
from scipy.special import logit

print("=== BUILDING TEMPORAL TRANSFER REGRESSOR (M6..M2 -> M1 to predict M0) ===")

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")

def get_channel_flows(df):
    f = lambda c: df[c].fillna(0).values.astype(float)
    flows = {}
    for m in range(1, 7):
        flows[f'in_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in in_ch)
        flows[f'out_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in out_ch)
        flows[f'bal_m{m}'] = f(f"m{m}_daily_avg_bal")
    return flows

fl_tr = get_channel_flows(train)
fl_te = get_channel_flows(test)

# Let's build features for predicting M(t) from M(t+1)..M(t+4)
# When t = 1: inputs are m2, m3, m4, m5, m6
def build_reg_features(fl, lag):
    # lag=1 means inputs are m2..m6 (predicting m1)
    # lag=0 means inputs are m1..m5 (predicting m0)
    X = []
    # 5 monthly balances
    for i in range(1, 6):
        m = i + lag
        X.append(np.log1p(fl[f'bal_m{m}']))
        X.append(np.log1p(fl[f'in_m{m}']))
        X.append(np.log1p(fl[f'out_m{m}']))
        X.append(fl[f'in_m{m}'] - fl[f'out_m{m}'])
    
    # Dynamics across the 5 months
    m_near = 1 + lag
    m_far = 5 + lag
    X.append(np.log1p(fl[f'bal_m{m_near}']) - np.log1p(fl[f'bal_m{m_far}']))
    X.append(np.log1p(fl[f'in_m{m_near}']) - np.log1p(fl[f'in_m{m_far}']))
    X.append(np.log1p(fl[f'out_m{m_near}']) - np.log1p(fl[f'out_m{m_far}']))
    
    # Short term trend (near vs near+1)
    X.append(np.log1p(fl[f'bal_m{m_near}']) - np.log1p(fl[f'bal_m{m_near+1}']))
    X.append(np.log1p(fl[f'in_m{m_near}']) - np.log1p(fl[f'in_m{m_near+1}']))
    X.append(np.log1p(fl[f'out_m{m_near}']) - np.log1p(fl[f'out_m{m_near+1}']))
    
    # Runway in nearest month
    runway_near = (fl[f'bal_m{m_near}'] + 1.0) / (fl[f'out_m{m_near}'] + 1.0)
    X.append(np.log1p(runway_near))
    
    return np.column_stack(X)

X_tr_lag1 = build_reg_features(fl_tr, lag=1) # inputs m2..m6
X_tr_lag0 = build_reg_features(fl_tr, lag=0) # inputs m1..m5
X_te_lag0 = build_reg_features(fl_te, lag=0) # test inputs m1..m5

print(f"Feature matrix shape: {X_tr_lag1.shape}")

# Target: log1p(m1_daily_avg_bal)
y_bal_m1 = np.log1p(fl_tr['bal_m1'])
# Target: log1p(m1_outflow)
y_out_m1 = np.log1p(fl_tr['out_m1'])
# Target: log1p(m1_inflow)
y_in_m1 = np.log1p(fl_tr['in_m1'])

# Train Fast LightGBM regressors
reg_bal = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1)
reg_bal.fit(X_tr_lag1, y_bal_m1)
pred_bal_m1 = reg_bal.predict(X_tr_lag1)
print(f"Bal M1 Regressor R^2 on train: {r2_score(y_bal_m1, pred_bal_m1):.4f}")

reg_out = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1)
reg_out.fit(X_tr_lag1, y_out_m1)
pred_out_m1 = reg_out.predict(X_tr_lag1)
print(f"Out M1 Regressor R^2 on train: {r2_score(y_out_m1, pred_out_m1):.4f}")

reg_in = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1)
reg_in.fit(X_tr_lag1, y_in_m1)
pred_in_m1 = reg_in.predict(X_tr_lag1)
print(f"In M1 Regressor R^2 on train:  {r2_score(y_in_m1, pred_in_m1):.4f}")

# Now PREDICT M0 for train and test!
pred_bal_m0_tr = reg_bal.predict(X_tr_lag0)
pred_out_m0_tr = reg_out.predict(X_tr_lag0)
pred_in_m0_tr = reg_in.predict(X_tr_lag0)

pred_bal_m0_te = reg_bal.predict(X_te_lag0)
pred_out_m0_te = reg_out.predict(X_te_lag0)
pred_in_m0_te = reg_in.predict(X_te_lag0)

# Derive predicted month 7 runway and burn metrics
pred_runway_m0_tr = pred_bal_m0_tr - pred_out_m0_tr
pred_burn_m0_tr = pred_out_m0_tr - pred_in_m0_tr
pred_drain_m0_tr = np.log1p(fl_tr['bal_m6']) - pred_bal_m0_tr

print("\nCorrelations of predicted M0 metrics with liquidity_stress_next_30d on train:")
print(f"  predicted log(bal_m0)    corr: {np.corrcoef(pred_bal_m0_tr, y_true)[0, 1]:+.5f}")
print(f"  predicted log(out_m0)    corr: {np.corrcoef(pred_out_m0_tr, y_true)[0, 1]:+.5f}")
print(f"  predicted log(in_m0)     corr: {np.corrcoef(pred_in_m0_tr, y_true)[0, 1]:+.5f}")
print(f"  predicted runway_m0      corr: {np.corrcoef(pred_runway_m0_tr, y_true)[0, 1]:+.5f}")
print(f"  predicted burn_m0        corr: {np.corrcoef(pred_burn_m0_tr, y_true)[0, 1]:+.5f}")
print(f"  predicted 7-month drain  corr: {np.corrcoef(pred_drain_m0_tr, y_true)[0, 1]:+.5f}")
