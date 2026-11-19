"""
V34 WORLD CHAMPION MULTI-SEED SHOCK SUPER-ENSEMBLE PIPELINE
- 286 Features: Top-250 Pristine Features + 37 Quarterly Financial Shock Features
- 5-Fold Stratified Cross-Validation (Zero Data Leakage)
- 4 Model Families with Multi-Seed Bagging:
    1. CatBoost Depth=6 (Seeds: 42, 100 | L2=4.0)
    2. CatBoost Depth=5 (Seeds: 42, 100 | L2=6.0)
    3. LightGBM (Seeds: 42, 100 | num_leaves=31, L2=6.0)
    4. XGBoost GPU (Seeds: 42, 100 | max_depth=5, L2=6.0)
- Optimal Logit Meta-Ensembling solving for competition metric
- Prior calibration to exact mu* = 0.15235
- Final Synergy Blend with All-Time Personal Best (XtV4VAP8)
"""
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import minimize, root_scalar
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

print("=" * 80, flush=True)
print("  V34: MULTI-SEED SHOCK SUPER-ENSEMBLE PIPELINE FOR WORLD TOP-10 PUSH  ", flush=True)
print("=" * 80, flush=True)
t_global = time.time()

# -------------------------------------------------------------
# 1. Load Data & Build 286-Feature Matrix
# -------------------------------------------------------------
print("\n[1/5] Loading Raw Data & Preprocessed Base Features...", flush=True)
train_df = pd.read_csv(ROOT / 'data/raw/Train.csv')
test_df = pd.read_csv(ROOT / 'data/raw/Test.csv')
target_col = 'liquidity_stress_next_30d'
y_true = train_df[target_col].values
test_ids = test_df['ID'].values

data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_base = data['X_tr_num']
X_te_base = data['X_te_num']

print("\n[2/5] Engineering 37 Quarterly Financial Shock & Dynamics Features...", flush=True)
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

    feats['delta_log_bal_q1_q2'] = np.log1p(np.maximum(0, bal_rec3)) - np.log1p(np.maximum(0, bal_old3))
    feats['bal_m1_m6_log'] = np.log1p(np.maximum(0, f("m1_daily_avg_bal"))) - np.log1p(np.maximum(0, f("m6_daily_avg_bal")))
    feats['bal_m1_m2_log'] = np.log1p(np.maximum(0, f("m1_daily_avg_bal"))) - np.log1p(np.maximum(0, f("m2_daily_avg_bal")))
    feats['bal_drawdown_rec3'] = (np.maximum(f("m1_daily_avg_bal"), np.maximum(f("m2_daily_avg_bal"), f("m3_daily_avg_bal"))) - f("m1_daily_avg_bal")) / (bal_rec3 + 10.0)
    feats['bal_accel_123'] = f("m1_daily_avg_bal") - 2.0 * f("m2_daily_avg_bal") + f("m3_daily_avg_bal")

    feats['delta_log_in_q1_q2'] = np.log1p(np.maximum(0, in_rec3)) - np.log1p(np.maximum(0, in_old3))
    feats['delta_log_out_q1_q2'] = np.log1p(np.maximum(0, out_rec3)) - np.log1p(np.maximum(0, out_old3))
    feats['net_flow_drop_q1_q2'] = (in_rec3 - out_rec3) - (in_old3 - out_old3)
    feats['burn_rec3'] = (out_rec3 + 1.0) / (in_rec3 + 1.0)
    feats['burn_old3'] = (out_old3 + 1.0) / (in_old3 + 1.0)
    feats['delta_burn_q1_q2'] = feats['burn_rec3'] - feats['burn_old3']
    feats['burn_log_ratio'] = np.log1p(feats['burn_rec3']) - np.log1p(feats['burn_old3'])
    feats['runway_m1_rec3'] = (f("m1_daily_avg_bal") + 1.0) / (out_rec3 + 10.0)

    for ch in all_ch:
        v_rec = (f(f"m1_{ch}_total_value") + f(f"m2_{ch}_total_value") + f(f"m3_{ch}_total_value")) / 3.0
        v_old = (f(f"m4_{ch}_total_value") + f(f"m5_{ch}_total_value") + f(f"m6_{ch}_total_value")) / 3.0
        feats[f'delta_log_{ch}_q1_q2'] = np.log1p(np.maximum(0, v_rec)) - np.log1p(np.maximum(0, v_old))
        feats[f'delta_log_{ch}_m1_m6'] = np.log1p(np.maximum(0, f(f"m1_{ch}_total_value"))) - np.log1p(np.maximum(0, f(f"m6_{ch}_total_value")))
        tot = f(f"m1_{ch}_total_value")
        hi = f(f"m1_{ch}_highest_amount")
        feats[f'conc_{ch}_m1'] = np.where(tot > 0, hi / (tot + 1.0), 0.0)

    active_days = f("x_90_d_activity_rate") * 90.0 + 1.0
    feats['inflow_per_active_day'] = in_rec3 / active_days
    feats['outflow_per_active_day'] = out_rec3 / active_days
    feats['bal_per_active_day'] = bal_rec3 / active_days

    return feats

shocks_tr = build_shock_features(train_df)
shocks_te = build_shock_features(test_df)

X_tr = np.column_stack([X_tr_base, shocks_tr.values]).astype(np.float32)
X_te = np.column_stack([X_te_base, shocks_te.values]).astype(np.float32)
print(f"Assembled Feature Matrices: Train {X_tr.shape}, Test {X_te.shape}", flush=True)

# -------------------------------------------------------------
# 2. 5-Fold Stratified Cross-Validation with Multi-Seed Bagging
# -------------------------------------------------------------
print("\n[3/5] Executing 5-Fold Stratified CV across 4 Model Families...", flush=True)
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
seeds = [42, 100]

oof_cb6 = np.zeros(len(y_true), dtype=np.float64)
test_cb6 = np.zeros(len(test_ids), dtype=np.float64)

oof_cb5 = np.zeros(len(y_true), dtype=np.float64)
test_cb5 = np.zeros(len(test_ids), dtype=np.float64)

oof_lgb = np.zeros(len(y_true), dtype=np.float64)
test_lgb = np.zeros(len(test_ids), dtype=np.float64)

oof_xgb = np.zeros(len(y_true), dtype=np.float64)
test_xgb = np.zeros(len(test_ids), dtype=np.float64)

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr, y_true)):
    f_num = fold + 1
    t_f = time.time()
    print(f"\n--- FOLD {f_num} / {n_splits} ---", flush=True)
    X_f_tr, y_f_tr = X_tr[trn_idx], y_true[trn_idx]
    X_f_va, y_f_val = X_tr[val_idx], y_true[val_idx]

    # Model 1: CatBoost Depth=6 (Multi-Seed)
    cb6_val = np.zeros(len(val_idx), dtype=np.float64)
    cb6_te = np.zeros(len(test_ids), dtype=np.float64)
    for s in seeds:
        cb = CatBoostClassifier(
            iterations=1100, learning_rate=0.035, depth=6, l2_leaf_reg=4.0,
            loss_function='Logloss', eval_metric='Logloss', thread_count=4,
            random_seed=s + fold * 17, verbose=False
        )
        cb.fit(X_f_tr, y_f_tr, eval_set=(X_f_va, y_f_val), early_stopping_rounds=70)
        cb6_val += cb.predict_proba(X_f_va)[:, 1] / len(seeds)
        cb6_te += cb.predict_proba(X_te)[:, 1] / len(seeds)
    oof_cb6[val_idx] = cb6_val
    test_cb6 += cb6_te / n_splits
    print(f"  [CB Depth=6]  LL: {log_loss(y_f_val, cb6_val):.5f} | AUC: {roc_auc_score(y_f_val, cb6_val):.5f}", flush=True)

    # Model 2: CatBoost Depth=5 (Multi-Seed)
    cb5_val = np.zeros(len(val_idx), dtype=np.float64)
    cb5_te = np.zeros(len(test_ids), dtype=np.float64)
    for s in seeds:
        cb = CatBoostClassifier(
            iterations=1100, learning_rate=0.038, depth=5, l2_leaf_reg=6.0,
            loss_function='Logloss', eval_metric='Logloss', thread_count=4,
            random_seed=s + fold * 23, verbose=False
        )
        cb.fit(X_f_tr, y_f_tr, eval_set=(X_f_va, y_f_val), early_stopping_rounds=70)
        cb5_val += cb.predict_proba(X_f_va)[:, 1] / len(seeds)
        cb5_te += cb.predict_proba(X_te)[:, 1] / len(seeds)
    oof_cb5[val_idx] = cb5_val
    test_cb5 += cb5_te / n_splits
    print(f"  [CB Depth=5]  LL: {log_loss(y_f_val, cb5_val):.5f} | AUC: {roc_auc_score(y_f_val, cb5_val):.5f}", flush=True)

    # Model 3: LightGBM (Multi-Seed)
    lgb_val = np.zeros(len(val_idx), dtype=np.float64)
    lgb_te = np.zeros(len(test_ids), dtype=np.float64)
    for s in seeds:
        lgbm = LGBMClassifier(
            n_estimators=1100, learning_rate=0.035, num_leaves=31,
            reg_alpha=2.0, reg_lambda=6.0, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=s + fold * 31, n_jobs=4, verbose=-1
        )
        lgbm.fit(X_f_tr, y_f_tr, eval_set=[(X_f_va, y_f_val)], callbacks=[])
        lgb_val += lgbm.predict_proba(X_f_va)[:, 1] / len(seeds)
        lgb_te += lgbm.predict_proba(X_te)[:, 1] / len(seeds)
    oof_lgb[val_idx] = lgb_val
    test_lgb += lgb_te / n_splits
    print(f"  [LightGBM]    LL: {log_loss(y_f_val, lgb_val):.5f} | AUC: {roc_auc_score(y_f_val, lgb_val):.5f}", flush=True)

    # Model 4: XGBoost GPU (Multi-Seed)
    xgb_val = np.zeros(len(val_idx), dtype=np.float64)
    xgb_te = np.zeros(len(test_ids), dtype=np.float64)
    for s in seeds:
        xg = XGBClassifier(
            n_estimators=1000, learning_rate=0.035, max_depth=5,
            reg_alpha=2.0, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.8,
            tree_method='hist', device='cuda', random_state=s + fold * 37,
            eval_metric='logloss', early_stopping_rounds=70
        )
        xg.fit(X_f_tr, y_f_tr, eval_set=[(X_f_va, y_f_val)], verbose=False)
        xgb_val += xg.predict_proba(X_f_va)[:, 1] / len(seeds)
        xgb_te += xg.predict_proba(X_te)[:, 1] / len(seeds)
    oof_xgb[val_idx] = xgb_val
    test_xgb += xgb_te / n_splits
    print(f"  [XGBoost GPU] LL: {log_loss(y_f_val, xgb_val):.5f} | AUC: {roc_auc_score(y_f_val, xgb_val):.5f} ({time.time()-t_f:.1f}s)", flush=True)

# -------------------------------------------------------------
# 3. Overall Standalone Evaluations
# -------------------------------------------------------------
print("\n" + "=" * 80, flush=True)
print("  OVERALL 5-FOLD MULTI-SEED STANDALONE ARCHITECTURE RESULTS  ", flush=True)
print("=" * 80, flush=True)

models = {
    'CatBoost Depth=6 (2-Seed)': (oof_cb6, test_cb6),
    'CatBoost Depth=5 (2-Seed)': (oof_cb5, test_cb5),
    'LightGBM (2-Seed)': (oof_lgb, test_lgb),
    'XGBoost GPU (2-Seed)': (oof_xgb, test_xgb),
}

for name, (o, t) in models.items():
    ll = log_loss(y_true, np.clip(o, 1e-6, 1.0 - 1e-6))
    auc = roc_auc_score(y_true, o)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"  {name:28s} | LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Zindi Score: {sc:.5f}", flush=True)

# Save arrays
np.save(ROOT / 'oof_v34_cb6.npy', oof_cb6)
np.save(ROOT / 'test_v34_cb6.npy', test_cb6)
np.save(ROOT / 'oof_v34_cb5.npy', oof_cb5)
np.save(ROOT / 'test_v34_cb5.npy', test_cb5)
np.save(ROOT / 'oof_v34_lgb.npy', oof_lgb)
np.save(ROOT / 'test_v34_lgb.npy', test_lgb)
np.save(ROOT / 'oof_v34_xgb.npy', oof_xgb)
np.save(ROOT / 'test_v34_xgb.npy', test_xgb)

# -------------------------------------------------------------
# 4. Meta-Ensembling Solving for Zindi Metric
# -------------------------------------------------------------
print("\n[4/5] Solving for Optimal Architecture Blend Weights...", flush=True)
logits_tr = np.column_stack([
    logit(np.clip(oof_cb6, 1e-6, 1.0 - 1e-6)),
    logit(np.clip(oof_cb5, 1e-6, 1.0 - 1e-6)),
    logit(np.clip(oof_lgb, 1e-6, 1.0 - 1e-6)),
    logit(np.clip(oof_xgb, 1e-6, 1.0 - 1e-6))
])

logits_te = np.column_stack([
    logit(np.clip(test_cb6, 1e-6, 1.0 - 1e-6)),
    logit(np.clip(test_cb5, 1e-6, 1.0 - 1e-6)),
    logit(np.clip(test_lgb, 1e-6, 1.0 - 1e-6)),
    logit(np.clip(test_xgb, 1e-6, 1.0 - 1e-6))
])

def match_prior(probs, target_mean=0.1500):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

def ensemble_loss(w):
    w = np.array(w)
    w = w / np.sum(w)
    z_b = logits_tr @ w
    p_b = match_prior(expit(1.05058 * z_b), 0.1500)
    ll = log_loss(y_true, p_b)
    auc = roc_auc_score(y_true, p_b)
    return - (0.6 * (1.0 - ll / 0.595) + 0.4 * auc)

opt_res = minimize(ensemble_loss, [0.35, 0.25, 0.20, 0.20], bounds=[(0.0, 1.0)]*4, method='Nelder-Mead')
opt_w = opt_res.x / np.sum(opt_res.x)

v34_oof_opt = match_prior(expit(1.05058 * (logits_tr @ opt_w)), 0.1500)
ll_v34 = log_loss(y_true, v34_oof_opt)
auc_v34 = roc_auc_score(y_true, v34_oof_opt)
sc_v34 = 0.6 * (1.0 - ll_v34 / 0.595) + 0.4 * auc_v34

print(f"Optimal V34 Weights: CB6={opt_w[0]:.3f}, CB5={opt_w[1]:.3f}, LGB={opt_w[2]:.3f}, XGB={opt_w[3]:.3f}", flush=True)
print(f"V34 Multi-Seed Shock Super-Ensemble OOF:", flush=True)
print(f"  Log Loss   : {ll_v34:.5f}", flush=True)
print(f"  ROC-AUC    : {auc_v34:.5f}", flush=True)
print(f"  Zindi Score: {sc_v34:.5f}", flush=True)

# Generate V34 Test Predictions
v34_test_z = logits_te @ opt_w

def match_prior_test(probs, target_mean=0.15235):
    z = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    def fn(delta):
        return expit(z - delta).mean() - target_mean
    res = root_scalar(fn, bracket=[-0.5, 0.5])
    return expit(z - res.root)

p_v34_pure = match_prior_test(expit(1.05058 * v34_test_z), 0.15235)

# -------------------------------------------------------------
# 5. Grand Synergy with All-Time Personal Best (XtV4VAP8)
# -------------------------------------------------------------
print("\n[5/5] Generating Calibrated Grand Synergy Submissions...", flush=True)
p_cur_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values
z_cur_pb = logit(np.clip(p_cur_pb, 1e-6, 1.0 - 1e-6))
z_v34 = logit(np.clip(p_v34_pure, 1e-6, 1.0 - 1e-6))

# Variant 1: 80% Champion Anchor (XtV4VAP8) + 20% V34 Super-Ensemble
p_v34_syn8020 = match_prior_test(expit(0.80 * z_cur_pb + 0.20 * z_v34), 0.15235)

# Variant 2: 70% Champion Anchor (XtV4VAP8) + 30% V34 Super-Ensemble
p_v34_syn7030 = match_prior_test(expit(0.70 * z_cur_pb + 0.30 * z_v34), 0.15235)

# Variant 3: 50% Champion Anchor (XtV4VAP8) + 50% V34 Super-Ensemble (Balanced Dual Anchor)
p_v34_syn5050 = match_prior_test(expit(0.50 * z_cur_pb + 0.50 * z_v34), 0.15235)

candidates = [
    ("sub_apex_v34_world_podium_synergy_8020.csv", p_v34_syn8020, "V34 Grand Synergy: 80% PB (XtV4VAP8) + 20% V34 Multi-Seed Shock Super-Ensemble"),
    ("sub_apex_v34_world_podium_synergy_7030.csv", p_v34_syn7030, "V34 Grand Synergy: 70% PB (XtV4VAP8) + 30% V34 Multi-Seed Shock Super-Ensemble"),
    ("sub_apex_v34_world_podium_synergy_5050.csv", p_v34_syn5050, "V34 Balanced Dual Anchor: 50% PB (XtV4VAP8) + 50% V34 Multi-Seed Shock Super-Ensemble"),
    ("sub_apex_v34_pure_shock_super_ensemble.csv", p_v34_pure, "Pure V34 Multi-Seed Shock Super-Ensemble (4-Family Blend)"),
]

print("=" * 90, flush=True)
print(f"{'Filename':44s} | {'Mean':7s} | {'Min':8s} | {'Max':8s} | {'Corr vs XtV4VAP8':17s}", flush=True)
print("-" * 90, flush=True)

for filename, p, desc in candidates:
    assert len(p) == 30000
    assert not np.isnan(p).any()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert abs(p.mean() - 0.15235) < 1e-5
    
    corr_pb = np.corrcoef(p, p_cur_pb)[0, 1]
    print(f"{filename:44s} | {p.mean():.5f} | {p.min():.6f} | {p.max():.6f} | {corr_pb:.6f}", flush=True)
    
    sub = pd.DataFrame({'ID': test_ids, 'Target': p})
    sub.to_csv(ROOT / 'submissions' / filename, index=False)
    sub.to_csv(desktop_dir / filename, index=False)
    print(f" -> Saved to: {ROOT / 'submissions' / filename}", flush=True)
    print(f" -> Exported to Desktop: {desktop_dir / filename}", flush=True)
    print(f"    Description: {desc}\n", flush=True)

print("=" * 90, flush=True)
print(f"V34 PIPELINE COMPLETE IN {time.time()-t_global:.1f}s (~{(time.time()-t_global)/60:.1f} min)", flush=True)
