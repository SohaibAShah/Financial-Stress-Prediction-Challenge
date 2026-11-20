import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

print("Loading Train.csv and Test.csv for V37 Volatility & Net Cashflow Boost...")
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

def comp_score(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    ll = log_loss(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    return score, ll, auc

def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

def compute_volatility_features(df):
    feats = {}
    
    # Balances
    bals = [df[f'm{i}_daily_avg_bal'].values for i in range(1, 7)]
    bal_mat = np.column_stack(bals)
    b_mean = np.mean(bal_mat, axis=1)
    b_std = np.std(bal_mat, axis=1)
    feats['bal_cv'] = b_std / (np.abs(b_mean) + 1.0)
    feats['bal_std'] = b_std
    
    # Inflows
    in_m = []
    for i in range(1, 7):
        in_i = df[f'm{i}_deposit_total_value'].values + df[f'm{i}_received_total_value'].values + df[f'm{i}_transfer_from_bank_total_value'].values
        in_m.append(in_i)
    in_mat = np.column_stack(in_m)
    in_mean = np.mean(in_mat, axis=1)
    in_std = np.std(in_mat, axis=1)
    feats['in_cv'] = in_std / (np.abs(in_mean) + 1.0)
    feats['in_std'] = in_std
    
    # Outflows M1
    out_m1 = df['m1_withdraw_total_value'].values + df['m1_paybill_total_value'].values + df['m1_merchantpay_total_value'].values + df['m1_mm_send_total_value'].values
    in_m1 = in_m[0]
    
    # Net cashflow and ratios
    feats['net_cashflow_m1'] = in_m1 - out_m1
    feats['net_cashflow_ratio_m1'] = (in_m1 - out_m1) / (in_m1 + out_m1 + 1.0)
    feats['runway_log_m1'] = np.log1p(np.maximum(bals[0], 0)) - np.log1p(out_m1 / 30.0)
    feats['emergency_ratio_m1'] = df['m1_withdraw_total_value'].values / (df['m1_paybill_total_value'].values + df['m1_merchantpay_total_value'].values + 1.0)
    
    # Quarterly Shock
    q1_bal = np.mean(bals[:3], axis=0)
    q2_bal = np.mean(bals[3:], axis=0)
    feats['q_bal_log_delta'] = np.log1p(np.maximum(q1_bal, 0)) - np.log1p(np.maximum(q2_bal, 0))
    
    q1_in = np.mean(in_m[:3], axis=0)
    q2_in = np.mean(in_m[3:], axis=0)
    feats['q_in_log_delta'] = np.log1p(np.maximum(q1_in, 0)) - np.log1p(np.maximum(q2_in, 0))
    
    return pd.DataFrame(feats)

print("Engineering volatility & shock features...")
F_train = compute_volatility_features(train)
F_test = compute_volatility_features(test)

# Base numerical and categorical columns
cat_cols = ['gender', 'region', 'smartphone', 'segment', 'earning_pattern']
for c in cat_cols:
    train[c] = train[c].astype(str).fillna('missing')
    test[c] = test[c].astype(str).fillna('missing')

num_cols = [c for c in train.columns if c not in cat_cols + ['ID', 'liquidity_stress_next_30d']]

X_tr = pd.concat([train[num_cols + cat_cols], F_train], axis=1)
X_te = pd.concat([test[num_cols + cat_cols], F_test], axis=1)
print(f"Total features: {X_tr.shape[1]}")

# 5-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(train))
test_preds = np.zeros(len(test))

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr, y)):
    X_train_f, y_train_f = X_tr.iloc[trn_idx], y[trn_idx]
    X_val_f, y_val_f = X_tr.iloc[val_idx], y[val_idx]
    
    trn_pool = Pool(X_train_f, y_train_f, cat_features=cat_cols)
    val_pool = Pool(X_val_f, y_val_f, cat_features=cat_cols)
    te_pool = Pool(X_te, cat_features=cat_cols)
    
    model = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.035,
        depth=6,
        loss_function='Logloss',
        eval_metric='Logloss',
        random_seed=42 + fold,
        task_type='CPU',
        thread_count=4,
        verbose=300
    )
    
    model.fit(trn_pool, eval_set=val_pool, early_stopping_rounds=100, use_best_model=True)
    
    oof_preds[val_idx] = model.predict_proba(val_pool)[:, 1]
    test_preds += model.predict_proba(te_pool)[:, 1] / 5.0
    
    s_f, ll_f, auc_f = comp_score(y_val_f, oof_preds[val_idx])
    print(f"Fold {fold+1} Score: {s_f:.5f} | LogLoss: {ll_f:.5f} | AUC: {auc_f:.5f}")

score_v37, ll_v37, auc_v37 = comp_score(y, oof_preds)
print(f"\n=== V37 OVERALL OOF ===")
print(f"Score: {score_v37:.5f} | LogLoss: {ll_v37:.5f} | AUC: {auc_v37:.5f}")

np.save(ROOT / 'oof_v37_volatility_cb.npy', oof_preds)
np.save(ROOT / 'test_v37_volatility_cb.npy', test_preds)
print("Saved oof_v37_volatility_cb.npy and test_v37_volatility_cb.npy")
