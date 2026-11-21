import time
import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

print("=" * 80)
print("  V47: 5-FOLD TRAJECTORY-AUGMENTED CATBOOST (GPU ACCELERATED)  ")
print("=" * 80)
t_start = time.time()

# 1. Load Data
train_df = pd.read_csv(ROOT / 'data/raw/Train.csv')
test_df = pd.read_csv(ROOT / 'data/raw/Test.csv')
target_col = 'liquidity_stress_next_30d'
y_true = train_df[target_col].values
test_ids = test_df['ID'].values

data = np.load(ROOT / 'data/processed/top250_data.npz', allow_pickle=True)
X_tr_base = data['X_tr_num']
X_te_base = data['X_te_num']

# 2. Build 7 Longitudinal Trajectory Super-Features
def build_trajectory_features(df):
    f = lambda c: df[c].fillna(0).values.astype(float)
    feats = pd.DataFrame(index=df.index)
    
    bals = np.column_stack([f(f'm{m}_daily_avg_bal') for m in range(1, 7)])
    m123 = np.mean(bals[:, :3], axis=1)
    m456 = np.mean(bals[:, 3:], axis=1)
    
    # 1. Longitudinal Balance Delta (Log Scale) - r = -0.2885
    feats['bal_trend_log_delta_3m_vs_6m'] = np.log1p(np.maximum(m123, 0)) - np.log1p(np.maximum(m456, 0))
    # 2. Extreme 6-Month Deceleration
    feats['bal_m1_m6_log'] = np.log1p(np.maximum(bals[:, 0], 0)) - np.log1p(np.maximum(bals[:, 5], 0))
    # 3. Acute Month-Over-Month Shock
    feats['bal_m1_m2_log'] = np.log1p(np.maximum(bals[:, 0], 0)) - np.log1p(np.maximum(bals[:, 1], 0))
    # 4. Recent Drawdown
    feats['bal_drawdown_rec3'] = (np.maximum(bals[:, 0], np.maximum(bals[:, 1], bals[:, 2])) - bals[:, 0]) / (m123 + 10.0)
    
    # Inflow matrix across 6 months
    in_m = []
    for m in range(1, 7):
        in_i = f(f'm{m}_deposit_total_value') + f(f'm{m}_received_total_value') + f(f'm{m}_transfer_from_bank_total_value')
        in_m.append(in_i)
    in_mat = np.column_stack(in_m)
    
    # 5. Inflow Volatility (CV)
    feats['in_cv'] = np.std(in_mat, axis=1) / (np.mean(in_mat, axis=1) + 1.0)
    
    out_m1 = f('m1_withdraw_total_value') + f('m1_paybill_total_value') + f('m1_merchantpay_total_value') + f('m1_mm_send_total_value')
    # 6. M1 Net Cashflow Ratio
    feats['net_cashflow_ratio_m1'] = (in_m[0] - out_m1) / (in_m[0] + out_m1 + 1.0)
    # 7. M1 Net Burn vs Current Balance
    feats['net_burn_m2'] = (out_m1 - in_m[0]) / (np.maximum(bals[:, 0], 0) + 1.0)
    
    return feats

print("\nExtracting 7 Longitudinal Trajectory Super-Features...")
traj_tr = build_trajectory_features(train_df)
traj_te = build_trajectory_features(test_df)

for c in traj_tr.columns:
    print(f"  {c:32s} | Train Mean: {traj_tr[c].mean():.4f} | Test Mean: {traj_te[c].mean():.4f}")

X_tr = np.column_stack([X_tr_base, traj_tr.values]).astype(np.float32)
X_te = np.column_stack([X_te_base, traj_te.values]).astype(np.float32)
print(f"Total Feature Matrix Shape: Train {X_tr.shape}, Test {X_te.shape}")

# 3. 5-Fold Stratified CV
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
seeds = [42, 2024]

oof_cb = np.zeros(len(y_true), dtype=np.float64)
test_cb = np.zeros(len(test_ids), dtype=np.float64)

print(f"\nStarting 5-Fold CatBoost Training on GPU across {len(seeds)} Seeds...")
for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr, y_true)):
    t_f = time.time()
    X_f_tr, y_f_tr = X_tr[trn_idx], y_true[trn_idx]
    X_f_va, y_f_val = X_tr[val_idx], y_true[val_idx]
    
    fold_oof = np.zeros(len(val_idx), dtype=np.float64)
    fold_test = np.zeros(len(test_ids), dtype=np.float64)
    
    for s in seeds:
        cb = CatBoostClassifier(
            iterations=1400,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=4.0,
            loss_function='Logloss',
            eval_metric='Logloss',
            task_type='GPU',
            random_seed=s + fold * 17,
            verbose=False
        )
        cb.fit(X_f_tr, y_f_tr, eval_set=(X_f_va, y_f_val), early_stopping_rounds=70)
        fold_oof += cb.predict_proba(X_f_va)[:, 1] / len(seeds)
        fold_test += cb.predict_proba(X_te)[:, 1] / len(seeds)
        
    oof_cb[val_idx] = fold_oof
    test_cb += fold_test / n_splits
    
    ll_f = log_loss(y_f_val, fold_oof)
    auc_f = roc_auc_score(y_f_val, fold_oof)
    sc_f = 0.6 * (1.0 - ll_f / 0.595) + 0.4 * auc_f
    print(f"  Fold {fold+1} Finished ({time.time()-t_f:.1f}s) -> LogLoss: {ll_f:.5f} | AUC: {auc_f:.5f} | Score: {sc_f:.5f}")

ll_tot = log_loss(y_true, oof_cb)
auc_tot = roc_auc_score(y_true, oof_cb)
sc_tot = 0.6 * (1.0 - ll_tot / 0.595) + 0.4 * auc_tot

print("\n" + "=" * 80)
print(f"V47 CatBoost Trajectory Full 5-Fold OOF Results:")
print(f"  Log Loss   : {ll_tot:.5f}")
print(f"  ROC-AUC    : {auc_tot:.5f}")
print(f"  Zindi Score: {sc_tot:.5f}")
print(f"  Total Time : {time.time()-t_start:.1f}s")
print("=" * 80)

# Save arrays
np.save(ROOT / 'oof_v47_cb_trajectory.npy', oof_cb)
np.save(ROOT / 'test_v47_cb_trajectory.npy', test_cb)
print(f"Saved: {ROOT / 'oof_v47_cb_trajectory.npy'}")
print(f"Saved: {ROOT / 'test_v47_cb_trajectory.npy'}")
