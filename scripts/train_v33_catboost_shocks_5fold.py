import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

print("=" * 80)
print("  V33: 5-FOLD CATBOOST WITH QUARTERLY FINANCIAL SHOCK FEATURES  ")
print("=" * 80)
t_start = time.time()

# 1. Load Data
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = data['X_tr_num']
X_te_base = data['X_te_num']

# 2. Engineer 37 Quarterly Financial Shock Features
in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
all_ch = ("deposit", "received", "transfer_from_bank", "withdraw", "paybill", "merchantpay", "mm_send")

def build_shock_features(df):
    f = lambda c: df[c].fillna(0).values.astype(float)
    feats = pd.DataFrame(index=df.index)
    
    in_rec3 = (sum(f(f"m1_{c}_total_value") for c in in_ch) + 
               sum(f(f"m2_{c}_total_value") for c in in_ch) + 
               sum(f(f"m3_{c}_total_value") for c in in_ch)) / 3.0
    out_rec3 = (sum(f(f"m1_{c}_total_value") for c in out_ch) + 
                sum(f(f"m2_{c}_total_value") for c in out_ch) + 
                sum(f(f"m3_{c}_total_value") for c in out_ch)) / 3.0
    in_old3 = (sum(f(f"m4_{c}_total_value") for c in in_ch) + 
               sum(f(f"m5_{c}_total_value") for c in in_ch) + 
               sum(f(f"m6_{c}_total_value") for c in in_ch)) / 3.0
    out_old3 = (sum(f(f"m4_{c}_total_value") for c in out_ch) + 
                sum(f(f"m5_{c}_total_value") for c in out_ch) + 
                sum(f(f"m6_{c}_total_value") for c in out_ch)) / 3.0

    bal_rec3 = (f("m1_daily_avg_bal") + f("m2_daily_avg_bal") + f("m3_daily_avg_bal")) / 3.0
    bal_old3 = (f("m4_daily_avg_bal") + f("m5_daily_avg_bal") + f("m6_daily_avg_bal")) / 3.0

    # 1. Quarterly Balance Shocks
    feats['delta_log_bal_q1_q2'] = np.log1p(np.maximum(0, bal_rec3)) - np.log1p(np.maximum(0, bal_old3))
    feats['bal_m1_m6_log'] = np.log1p(np.maximum(0, f("m1_daily_avg_bal"))) - np.log1p(np.maximum(0, f("m6_daily_avg_bal")))
    feats['bal_m1_m2_log'] = np.log1p(np.maximum(0, f("m1_daily_avg_bal"))) - np.log1p(np.maximum(0, f("m2_daily_avg_bal")))
    feats['bal_drawdown_rec3'] = (np.maximum(f("m1_daily_avg_bal"), np.maximum(f("m2_daily_avg_bal"), f("m3_daily_avg_bal"))) - f("m1_daily_avg_bal")) / (bal_rec3 + 10.0)
    feats['bal_accel_123'] = f("m1_daily_avg_bal") - 2.0 * f("m2_daily_avg_bal") + f("m3_daily_avg_bal")

    # 2. Quarterly Cashflow Log Differences
    feats['delta_log_in_q1_q2'] = np.log1p(np.maximum(0, in_rec3)) - np.log1p(np.maximum(0, in_old3))
    feats['delta_log_out_q1_q2'] = np.log1p(np.maximum(0, out_rec3)) - np.log1p(np.maximum(0, out_old3))
    feats['net_flow_drop_q1_q2'] = (in_rec3 - out_rec3) - (in_old3 - out_old3)
    feats['burn_rec3'] = (out_rec3 + 1.0) / (in_rec3 + 1.0)
    feats['burn_old3'] = (out_old3 + 1.0) / (in_old3 + 1.0)
    feats['delta_burn_q1_q2'] = feats['burn_rec3'] - feats['burn_old3']
    feats['burn_log_ratio'] = np.log1p(feats['burn_rec3']) - np.log1p(feats['burn_old3'])
    feats['runway_m1_rec3'] = (f("m1_daily_avg_bal") + 1.0) / (out_rec3 + 10.0)

    # 3. Channel Specific Log Differences (Q1 vs Q2)
    for ch in all_ch:
        v_rec = (f(f"m1_{ch}_total_value") + f(f"m2_{ch}_total_value") + f(f"m3_{ch}_total_value")) / 3.0
        v_old = (f(f"m4_{ch}_total_value") + f(f"m5_{ch}_total_value") + f(f"m6_{ch}_total_value")) / 3.0
        feats[f'delta_log_{ch}_q1_q2'] = np.log1p(np.maximum(0, v_rec)) - np.log1p(np.maximum(0, v_old))
        feats[f'delta_log_{ch}_m1_m6'] = np.log1p(np.maximum(0, f(f"m1_{ch}_total_value"))) - np.log1p(np.maximum(0, f(f"m6_{ch}_total_value")))
        
        # Immediate concentration
        tot = f(f"m1_{ch}_total_value")
        hi = f(f"m1_{ch}_highest_amount")
        feats[f'conc_{ch}_m1'] = np.where(tot > 0, hi / (tot + 1.0), 0.0)

    # 4. Activity Decoupling
    active_days = f("x_90_d_activity_rate") * 90.0 + 1.0
    feats['inflow_per_active_day'] = in_rec3 / active_days
    feats['outflow_per_active_day'] = out_rec3 / active_days
    feats['bal_per_active_day'] = bal_rec3 / active_days

    return feats

shocks_tr = build_shock_features(train)
shocks_te = build_shock_features(test)

X_tr_aug = np.column_stack([X_tr_base, shocks_tr.values])
X_te_aug = np.column_stack([X_te_base, shocks_te.values])
print(f"Feature Matrices: Train {X_tr_aug.shape}, Test {X_te_aug.shape} (built in {time.time()-t_start:.1f}s)")

# 3. 5-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_cb_shocks = np.zeros(len(y_true), dtype=np.float64)
test_cb_shocks = np.zeros(len(test_ids), dtype=np.float64)

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr_aug, y_true)):
    t_f = time.time()
    cb = CatBoostClassifier(
        iterations=1200,
        learning_rate=0.035,
        depth=6,
        l2_leaf_reg=4.0,
        loss_function='Logloss',
        eval_metric='Logloss',
        thread_count=6,
        random_seed=42 + fold * 17,
        verbose=False
    )
    cb.fit(
        X_tr_aug[trn_idx], y_true[trn_idx],
        eval_set=(X_tr_aug[val_idx], y_true[val_idx]),
        early_stopping_rounds=70
    )
    val_p = cb.predict_proba(X_tr_aug[val_idx])[:, 1]
    oof_cb_shocks[val_idx] = val_p
    test_cb_shocks += cb.predict_proba(X_te_aug)[:, 1] / 5.0
    
    f_ll = log_loss(y_true[val_idx], np.clip(val_p, 1e-6, 1.0 - 1e-6))
    f_auc = roc_auc_score(y_true[val_idx], val_p)
    f_sc = 0.6 * (1.0 - f_ll / 0.595) + 0.4 * f_auc
    print(f"  Fold {fold+1}/5 -> Iter: {cb.get_best_iteration():4d} | LogLoss: {f_ll:.5f} | AUC: {f_auc:.5f} | Score: {f_sc:.5f} ({time.time()-t_f:.1f}s)")

tot_ll = log_loss(y_true, np.clip(oof_cb_shocks, 1e-6, 1.0 - 1e-6))
tot_auc = roc_auc_score(y_true, oof_cb_shocks)
tot_sc = 0.6 * (1.0 - tot_ll / 0.595) + 0.4 * tot_auc

print("\n" + "=" * 80)
print(f"5-FOLD CATBOOST WITH FINANCIAL SHOCKS (STANDALONE OOF):")
print(f"  Log Loss   : {tot_ll:.5f}")
print(f"  ROC-AUC    : {tot_auc:.5f}")
print(f"  Zindi Score: {tot_sc:.5f}")
print("=" * 80)

# Save arrays
np.save(ROOT / 'oof_v33_cb_shocks.npy', oof_cb_shocks)
np.save(ROOT / 'test_v33_cb_shocks.npy', test_cb_shocks)

# 4. Calibration & Blending with Champion Anchor
def match_prior(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

# Load our Current All-Time Personal Best
# XtV4VAP8 (sub_apex_v31_asymmetric_apex_w6040.csv) -> 0.740325099
p_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values

# Sharpen and calibrate pure shock predictions
z_shocks = logit(np.clip(test_cb_shocks, 1e-6, 1.0 - 1e-6))
p_shocks_cal = match_prior(expit(1.05058 * z_shocks), 0.15235)

z_pb = logit(np.clip(p_pb, 1e-6, 1.0 - 1e-6))

# Candidate 1: 90% Champion Anchor (XtV4VAP8) + 10% Shock CatBoost
z_syn_9010 = 0.90 * z_pb + 0.10 * z_shocks
p_syn_9010 = match_prior(expit(z_syn_9010), 0.15235)

# Candidate 2: 85% Champion Anchor (XtV4VAP8) + 15% Shock CatBoost
z_syn_8515 = 0.85 * z_pb + 0.15 * z_shocks
p_syn_8515 = match_prior(expit(z_syn_8515), 0.15235)

# Candidate 3: 80% Champion Anchor (XtV4VAP8) + 20% Shock CatBoost
z_syn_8020 = 0.80 * z_pb + 0.20 * z_shocks
p_syn_8020 = match_prior(expit(z_syn_8020), 0.15235)

candidates = [
    ("sub_apex_v33_shock_synergy_9010.csv", p_syn_9010, "Apex Shock Synergy (90% PB XtV4VAP8 + 10% Quarterly Shock CatBoost)"),
    ("sub_apex_v33_shock_synergy_8515.csv", p_syn_8515, "Apex Shock Synergy (85% PB XtV4VAP8 + 15% Quarterly Shock CatBoost)"),
    ("sub_apex_v33_shock_synergy_8020.csv", p_syn_8020, "Apex Shock Synergy (80% PB XtV4VAP8 + 20% Quarterly Shock CatBoost)"),
]

print("\n" + "=" * 90)
print(f"{'Filename':44s} | {'Mean':7s} | {'Min':8s} | {'Max':8s} | {'Corr vs XtV4VAP8':17s}")
print("-" * 90)

for filename, p, desc in candidates:
    assert len(p) == 30000
    assert not np.isnan(p).any()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert abs(p.mean() - 0.15235) < 1e-5
    
    corr_pb = np.corrcoef(p, p_pb)[0, 1]
    print(f"{filename:44s} | {p.mean():.5f} | {p.min():.6f} | {p.max():.6f} | {corr_pb:.6f}")
    
    sub = pd.DataFrame({'ID': test_ids, 'Target': p})
    sub.to_csv(ROOT / 'submissions' / filename, index=False)
    sub.to_csv(desktop_dir / filename, index=False)
    print(f" -> Saved to: {ROOT / 'submissions' / filename}")
    print(f" -> Exported to Desktop: {desktop_dir / filename}")
    print(f"    Description: {desc}\n")

print("=" * 90)
print(f"ALL V33 CANDIDATES GENERATED IN {time.time()-t_start:.1f}s (~{(time.time()-t_start)/60:.1f} min)")
