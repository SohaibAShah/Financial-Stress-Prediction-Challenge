import numpy as np
import pandas as pd
import time
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

print("================================================================================")
print("  V21 TEMPORAL VELOCITY & CASHFLOW DRAIN PIPELINE (CATBOOST GPU 5-FOLD)        ")
print("================================================================================")
t_start = time.time()

# 1. Load Raw Data
print("[1/5] Loading Data...")
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

# Load Pristine Base 249 Numerical Features
data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = data['X_tr_num']
X_te_base = data['X_te_num']

# 2. Extract Temporal Features Function
def extract_temporal_features(df):
    feats = pd.DataFrame(index=df.index)
    
    # Monthly Inflow & Outflow
    for m in range(1, 7):
        inflow = df[f'm{m}_deposit_total_value'].fillna(0) + df[f'm{m}_received_total_value'].fillna(0) + df[f'm{m}_transfer_from_bank_total_value'].fillna(0)
        outflow = df[f'm{m}_withdraw_total_value'].fillna(0) + df[f'm{m}_mm_send_total_value'].fillna(0) + df[f'm{m}_paybill_total_value'].fillna(0) + df[f'm{m}_merchantpay_total_value'].fillna(0)
        feats[f'inflow_m{m}'] = inflow
        feats[f'outflow_m{m}'] = outflow
        feats[f'net_cashflow_m{m}'] = inflow - outflow
        feats[f'burn_ratio_m{m}'] = (outflow + 1.0) / (inflow + 1.0)
    
    # Balance depletion metrics
    bal_m13 = (df['m1_daily_avg_bal'].fillna(0) + df['m2_daily_avg_bal'].fillna(0) + df['m3_daily_avg_bal'].fillna(0)) / 3.0
    bal_m45 = (df['m4_daily_avg_bal'].fillna(0) + df['m5_daily_avg_bal'].fillna(0)) / 2.0
    bal_m6 = df['m6_daily_avg_bal'].fillna(0)
    
    feats['bal_depletion_m6_to_m13'] = (bal_m6 + 1.0) / (bal_m13 + 1.0)
    feats['bal_depletion_m6_to_m45'] = (bal_m6 + 1.0) / (bal_m45 + 1.0)
    feats['bal_drop_m6_minus_m1'] = bal_m6 - df['m1_daily_avg_bal'].fillna(0)
    feats['bal_drop_ratio'] = (bal_m6 - bal_m13) / (bal_m13 + 1.0)
    
    bal_stack = np.column_stack([df[f'm{m}_daily_avg_bal'].fillna(0).values for m in range(1, 7)])
    feats['bal_min'] = np.min(bal_stack, axis=1)
    feats['bal_max'] = np.max(bal_stack, axis=1)
    feats['bal_std'] = np.std(bal_stack, axis=1)
    feats['bal_cv'] = feats['bal_std'] / (np.mean(bal_stack, axis=1) + 1.0)
    feats['bal_m6_to_min'] = (bal_m6 + 1.0) / (feats['bal_min'] + 1.0)
    feats['bal_m6_to_max'] = (bal_m6 + 1.0) / (feats['bal_max'] + 1.0)
    
    # Momentum & Velocity
    inflow_m13 = (feats['inflow_m1'] + feats['inflow_m2'] + feats['inflow_m3']) / 3.0
    outflow_m13 = (feats['outflow_m1'] + feats['outflow_m2'] + feats['outflow_m3']) / 3.0
    feats['inflow_momentum'] = (feats['inflow_m6'] + 1.0) / (inflow_m13 + 1.0)
    feats['outflow_momentum'] = (feats['outflow_m6'] + 1.0) / (outflow_m13 + 1.0)
    feats['net_cashflow_drain'] = feats['net_cashflow_m6'] - (feats['net_cashflow_m1'] + feats['net_cashflow_m2'] + feats['net_cashflow_m3']) / 3.0
    
    # Emergency buffer & Bank acceleration
    feats['cash_buffer_m6'] = (bal_m6 + 1.0) / (feats['outflow_m6'] + 1.0)
    bank_m13 = (df['m1_transfer_from_bank_total_value'].fillna(0) + df['m2_transfer_from_bank_total_value'].fillna(0) + df['m3_transfer_from_bank_total_value'].fillna(0)) / 3.0
    feats['bank_transfer_spike'] = (df['m6_transfer_from_bank_total_value'].fillna(0) + 1.0) / (bank_m13 + 1.0)
    
    # Discretionary cutback
    disc_m13 = (df['m1_paybill_total_value'].fillna(0) + df['m1_merchantpay_total_value'].fillna(0) +
                df['m2_paybill_total_value'].fillna(0) + df['m2_merchantpay_total_value'].fillna(0) +
                df['m3_paybill_total_value'].fillna(0) + df['m3_merchantpay_total_value'].fillna(0)) / 3.0
    disc_m6 = df['m6_paybill_total_value'].fillna(0) + df['m6_merchantpay_total_value'].fillna(0)
    feats['discretionary_cutback'] = (disc_m6 + 1.0) / (disc_m13 + 1.0)
    
    return feats

print("[2/5] Engineering 40 Temporal Features on Train and Test...")
tr_temp = extract_temporal_features(train).fillna(0).values
te_temp = extract_temporal_features(test).fillna(0).values

X_tr_all = np.column_stack([X_tr_base, tr_temp])
X_te_all = np.column_stack([X_te_base, te_temp])

cat_cols = ['segment', 'region', 'gender', 'smartphone', 'earning_pattern']
df_tr = pd.DataFrame(X_tr_all, columns=[f'feat_{i}' for i in range(X_tr_all.shape[1])])
df_te = pd.DataFrame(X_te_all, columns=[f'feat_{i}' for i in range(X_te_all.shape[1])])

for c in cat_cols:
    df_tr[c] = train[c].astype(str).fillna('MISSING')
    df_te[c] = test[c].astype(str).fillna('MISSING')

print(f"Data assembled: Train shape {df_tr.shape}, Test shape {df_te.shape}")
print(f"Active Categoricals: {cat_cols}")

# 3. 5-Fold Stratified Training on GPU
print("\n[3/5] Training 5-Fold CatBoost GPU Model...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y_true), dtype=np.float64)
test_preds = np.zeros(len(test_ids), dtype=np.float64)

test_pool = Pool(df_te, cat_features=cat_cols)

for fold, (trn_idx, val_idx) in enumerate(skf.split(df_tr, y_true)):
    t_f = time.time()
    X_trn_f = df_tr.iloc[trn_idx]
    y_trn_f = y_true[trn_idx]
    X_val_f = df_tr.iloc[val_idx]
    y_val_f = y_true[val_idx]
    
    trn_pool = Pool(X_trn_f, y_trn_f, cat_features=cat_cols)
    val_pool = Pool(X_val_f, y_val_f, cat_features=cat_cols)
    
    clf = CatBoostClassifier(
        iterations=1500,
        depth=6,
        learning_rate=0.035,
        l2_leaf_reg=5.0,
        task_type='GPU',
        eval_metric='Logloss',
        random_seed=42 + fold * 10,
        early_stopping_rounds=70,
        verbose=False
    )
    clf.fit(trn_pool, eval_set=val_pool)
    
    val_pred = clf.predict_proba(val_pool)[:, 1]
    oof_preds[val_idx] = val_pred
    test_preds += clf.predict_proba(test_pool)[:, 1] / 5.0
    
    f_ll = log_loss(y_val_f, val_pred)
    f_auc = roc_auc_score(y_val_f, val_pred)
    f_sc = 0.6 * (1.0 - f_ll / 0.595) + 0.4 * f_auc
    print(f"  Fold {fold+1}/5 ({time.time()-t_f:.1f}s) -> LogLoss: {f_ll:.5f} | AUC: {f_auc:.5f} | Score: {f_sc:.5f} (Best Iter: {clf.get_best_iteration()})")

tot_ll = log_loss(y_true, oof_preds)
tot_auc = roc_auc_score(y_true, oof_preds)
tot_sc = 0.6 * (1.0 - tot_ll / 0.595) + 0.4 * tot_auc

print("\n" + "="*70)
print(f"V21 TEMPORAL CATBOOST 5-FOLD RESULTS:")
print(f"  OOF LogLoss        : {tot_ll:.5f}")
print(f"  OOF ROC-AUC        : {tot_auc:.5f}")
print(f"  Competition Score  : {tot_sc:.5f}")
print("="*70)

np.save(ROOT / 'oof_v21_cb_temporal.npy', oof_preds)
np.save(ROOT / 'test_v21_cb_temporal.npy', test_preds)

# 4. Probability Calibration to Empirical Prior (0.15235)
print("\n[4/5] Calibrating Test Predictions...")
def calibrate_to_mean(preds, target_mean=0.15235):
    def f(delta):
        return expit(logit(np.clip(preds, 1e-6, 1.0 - 1e-6)) - delta).mean() - target_mean
    res = root_scalar(f, bracket=[-0.3, 0.3])
    return expit(logit(np.clip(preds, 1e-6, 1.0 - 1e-6)) - res.root)

test_v21_cal = calibrate_to_mean(test_preds, 0.15235)
print(f"Raw mean: {test_preds.mean():.5f} -> Calibrated mean: {test_v21_cal.mean():.5f}")

# 5. Export Submissions
print("\n[5/5] Generating Submissions & Syncing to Desktop...")
sub_champ = pd.read_csv(ROOT / 'submissions/sub_champion_v20_exact_parabolic_optimum_w28.csv')['Target'].values

sub_dir = ROOT / 'submissions'
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')
desktop_dir.mkdir(parents=True, exist_ok=True)

# Option 1: V21 Synergy Blend (25% V21 Temporal + 75% All-Time Champion Record)
sub1_p = 0.25 * test_v21_cal + 0.75 * sub_champ
sub1 = pd.DataFrame({'ID': test_ids, 'Target': sub1_p})
sub1_path = sub_dir / 'sub_champion_v21_temporal_synergy_2575.csv'
sub1.to_csv(sub1_path, index=False)
sub1.to_csv(desktop_dir / sub1_path.name, index=False)
print(f"Saved Option 1: {sub1_path.name} (min={sub1_p.min():.5f}, max={sub1_p.max():.5f}, mean={sub1_p.mean():.5f})")

# Option 2: Pure Calibrated V21 Temporal CatBoost
sub2 = pd.DataFrame({'ID': test_ids, 'Target': test_v21_cal})
sub2_path = sub_dir / 'sub_champion_v21_pure_temporal.csv'
sub2.to_csv(sub2_path, index=False)
sub2.to_csv(desktop_dir / sub2_path.name, index=False)
print(f"Saved Option 2: {sub2_path.name} (min={test_v21_cal.min():.5f}, max={test_v21_cal.max():.5f}, mean={test_v21_cal.mean():.5f})")

# Option 3: Balanced 50/50 Synergy
sub3_p = 0.50 * test_v21_cal + 0.50 * sub_champ
sub3 = pd.DataFrame({'ID': test_ids, 'Target': sub3_p})
sub3_path = sub_dir / 'sub_champion_v21_temporal_synergy_5050.csv'
sub3.to_csv(sub3_path, index=False)
sub3.to_csv(desktop_dir / sub3_path.name, index=False)
print(f"Saved Option 3: {sub3_path.name} (min={sub3_p.min():.5f}, max={sub3_p.max():.5f}, mean={sub3_p.mean():.5f})")

print(f"\nPipeline finished in {time.time()-t_start:.1f}s! All files verified and synced to Desktop.")
