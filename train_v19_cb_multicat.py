import numpy as np
import pandas as pd
import time
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

print("=== V19 MULTI-CATEGORICAL CATBOOST PIPELINE ===")
t_start = time.time()

# 1. Load Data
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values

data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_num = data['X_tr_num']
X_te_num = data['X_te_num']
test_ids = test['ID'].values

cat_cols = ['segment', 'region', 'gender', 'smartphone', 'earning_pattern']

# Convert numericals + categoricals to DataFrames
df_train = pd.DataFrame(X_tr_num, columns=[f'num_{i}' for i in range(X_tr_num.shape[1])])
df_test = pd.DataFrame(X_te_num, columns=[f'num_{i}' for i in range(X_te_num.shape[1])])

for c in cat_cols:
    df_train[c] = train[c].astype(str).fillna('MISSING')
    df_test[c] = test[c].astype(str).fillna('MISSING')

print(f"Data ready: Train shape {df_train.shape}, Test shape {df_test.shape}")
print(f"Active Categorical Features: {cat_cols}")

# 2. 3-Seed 5-Fold Training on GPU
SEEDS = [42, 2024, 777]
oof_accum = np.zeros(len(y_true), dtype=np.float64)
test_accum = np.zeros(len(test_ids), dtype=np.float64)

for s_idx, seed in enumerate(SEEDS):
    print(f"\n>>> Starting Seed {seed} ({s_idx + 1}/{len(SEEDS)}) <<<")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    seed_oof = np.zeros(len(y_true), dtype=np.float64)
    seed_test = np.zeros(len(test_ids), dtype=np.float64)
    
    test_pool = Pool(df_test, cat_features=cat_cols)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(df_train, y_true)):
        t_fold = time.time()
        X_trn_f = df_train.iloc[trn_idx]
        y_trn_f = y_true[trn_idx]
        X_val_f = df_train.iloc[val_idx]
        y_val_f = y_true[val_idx]
        
        train_pool = Pool(X_trn_f, y_trn_f, cat_features=cat_cols)
        val_pool = Pool(X_val_f, y_val_f, cat_features=cat_cols)
        
        clf = CatBoostClassifier(
            iterations=1500,
            depth=6,
            learning_rate=0.035,
            l2_leaf_reg=5.0,
            task_type='GPU',
            eval_metric='Logloss',
            random_seed=seed + fold * 10,
            early_stopping_rounds=70,
            verbose=False
        )
        clf.fit(train_pool, eval_set=val_pool)
        
        val_preds = clf.predict_proba(val_pool)[:, 1]
        seed_oof[val_idx] = val_preds
        seed_test += clf.predict_proba(test_pool)[:, 1] / 5.0
        
        f_ll = log_loss(y_val_f, val_preds)
        f_auc = roc_auc_score(y_val_f, val_preds)
        f_sc = 0.6 * (1.0 - f_ll / 0.595) + 0.4 * f_auc
        print(f"  Seed {seed} Fold {fold+1}/5 ({time.time()-t_fold:.1f}s) -> LL: {f_ll:.5f} | AUC: {f_auc:.5f} | Score: {f_sc:.5f} (Best Iter: {clf.get_best_iteration()})")
        
    s_ll = log_loss(y_true, seed_oof)
    s_auc = roc_auc_score(y_true, seed_oof)
    s_sc = 0.6 * (1.0 - s_ll / 0.595) + 0.4 * s_auc
    print(f">> Seed {seed} 5-Fold OOF -> LogLoss: {s_ll:.5f} | AUC: {s_auc:.5f} | Score: {s_sc:.5f} <<")
    
    oof_accum += seed_oof / len(SEEDS)
    test_accum += seed_test / len(SEEDS)

tot_ll = log_loss(y_true, oof_accum)
tot_auc = roc_auc_score(y_true, oof_accum)
tot_sc = 0.6 * (1.0 - tot_ll / 0.595) + 0.4 * tot_auc

print("\n" + "="*70)
print(f"GRAND 3-SEED BAGGED V19 MULTI-CAT CATBOOST:")
print(f"  5-Fold OOF LogLoss : {tot_ll:.5f}")
print(f"  5-Fold OOF ROC-AUC : {tot_auc:.5f}")
print(f"  Competition Score  : {tot_sc:.5f}")
print(f"  Completed in       : {time.time()-t_start:.1f}s")
print("="*70)

# Save OOF and Test
np.save(ROOT / 'oof_v19_cb_multicat_3seed.npy', oof_accum)
np.save(ROOT / 'test_v19_cb_multicat_3seed.npy', test_accum)
print("Saved oof_v19_cb_multicat_3seed.npy and test_v19_cb_multicat_3seed.npy successfully!")
