import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit
from scipy.optimize import minimize
from pathlib import Path
import time

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

print("=== Loading Data and Base Predictions ===")
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
sub_template = pd.DataFrame({'ID': test['ID'].values, 'Target': 0.0})

# Base model OOFs and Tests
oof_paths_9 = [
    ROOT / 'oof_v18_cb_d7.npy',
    ROOT / 'oof_v18_xgb_gpu.npy',
    ROOT / 'oof_v12/oof_cb_d6.npy',
    ROOT / 'oof_v12/oof_cb_d5.npy',
    ROOT / 'oof_v12/oof_lgb.npy',
    ROOT / 'oof_v12/oof_xgb.npy',
    ROOT / 'oof_v11/oof_cb_d6.npy',
    ROOT / 'oof_v10/oof_cb_3seed.npy',
    ROOT / 'oof_v9/oof_cb_avg.npy'
]

test_paths_9 = [
    ROOT / 'test_v18_cb_d7.npy',
    ROOT / 'test_v18_xgb_gpu.npy',
    ROOT / 'oof_v12/test_cb_d6.npy',
    ROOT / 'oof_v12/test_cb_d5.npy',
    ROOT / 'oof_v12/test_lgb.npy',
    ROOT / 'oof_v12/test_xgb.npy',
    ROOT / 'oof_v11/test_cb_d6.npy',
    ROOT / 'oof_v10/test_cb_3seed.npy',
    ROOT / 'oof_v9/test_cb_avg.npy'
]

oof_list_9 = [np.load(p) for p in oof_paths_9]
test_list_9 = [np.load(p) for p in test_paths_9]

CLIP = 1e-5
X_meta_tr_9 = np.column_stack([logit(np.clip(p, CLIP, 1 - CLIP)) for p in oof_list_9])
X_meta_te_9 = np.column_stack([logit(np.clip(p, CLIP, 1 - CLIP)) for p in test_list_9])

# Domain features
seg_cats = ['HVC', 'LVC', 'MVC']
seg_dummies_tr = pd.get_dummies(pd.Categorical(train['segment'], categories=seg_cats), drop_first=True, dtype=float).values
seg_dummies_te = pd.get_dummies(pd.Categorical(test['segment'], categories=seg_cats), drop_first=True, dtype=float).values

med_arpu = train['arpu'].median()
arpu_tr = (np.log1p(train['arpu'].fillna(med_arpu).values) - 9.0) / 2.0
arpu_te = (np.log1p(test['arpu'].fillna(med_arpu).values) - 9.0) / 2.0

act_tr = train['x_90_d_activity_rate'].fillna(0).values
act_te = test['x_90_d_activity_rate'].fillna(0).values

X_tr_9 = np.column_stack([X_meta_tr_9, seg_dummies_tr, arpu_tr, act_tr]).astype(np.float32)
X_te_9 = np.column_stack([X_meta_te_9, seg_dummies_te, arpu_te, act_te]).astype(np.float32)

# Also create the 8-model version (omitting xgb_gpu) to strictly compare
cols_8 = [0] + list(range(2, 9))  # omit index 1 (xgb_gpu)
X_tr_8 = np.column_stack([X_meta_tr_9[:, cols_8], seg_dummies_tr, arpu_tr, act_tr]).astype(np.float32)
X_te_8 = np.column_stack([X_meta_te_9[:, cols_8], seg_dummies_te, arpu_te, act_te]).astype(np.float32)

print(f"Features: 8-model shape={X_tr_8.shape}, 9-model shape={X_tr_9.shape}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using compute device: {device}")

class MetaMLP(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(16, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def train_and_eval(X_tr, X_te, seeds=[42, 2024, 777], name="MetaMLP"):
    oof_accum = np.zeros(len(y_true), dtype=np.float64)
    test_accum = np.zeros(len(X_te), dtype=np.float64)
    n_seeds = len(seeds)
    
    for s_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        seed_oof = np.zeros(len(y_true))
        seed_test = np.zeros(len(X_te))
        
        for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr, y_true)):
            # Preload fold tensors to device for maximum GPU throughput
            x_trn_dev = torch.tensor(X_tr[trn_idx], device=device)
            y_trn_dev = torch.tensor(y_true[trn_idx], dtype=torch.float32, device=device)
            x_val_dev = torch.tensor(X_tr[val_idx], device=device)
            x_te_dev = torch.tensor(X_te, device=device)
            
            model = MetaMLP(X_tr.shape[1]).to(device)
            crit = nn.BCEWithLogitsLoss()
            opt = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
            
            n_samples = len(trn_idx)
            batch_size = 256
            best_ll = 1e5
            best_val_preds = None
            best_test_preds = None
            
            for epoch in range(12):
                model.train()
                perm = torch.randperm(n_samples, device=device)
                for b_start in range(0, n_samples, batch_size):
                    b_idx = perm[b_start:b_start + batch_size]
                    opt.zero_grad()
                    out = model(x_trn_dev[b_idx])
                    loss = crit(out, y_trn_dev[b_idx])
                    loss.backward()
                    opt.step()
                sched.step()
                
                model.eval()
                with torch.no_grad():
                    val_preds = torch.sigmoid(model(x_val_dev)).cpu().numpy()
                ll = log_loss(y_true[val_idx], np.clip(val_preds, 1e-6, 1-1e-6))
                if ll < best_ll:
                    best_ll = ll
                    best_val_preds = val_preds
                    with torch.no_grad():
                        best_test_preds = torch.sigmoid(model(x_te_dev)).cpu().numpy()
            
            seed_oof[val_idx] = best_val_preds
            seed_test += best_test_preds / 5.0
            
        seed_ll = log_loss(y_true, seed_oof)
        seed_auc = roc_auc_score(y_true, seed_oof)
        seed_sc = 0.6 * (1.0 - seed_ll / 0.595) + 0.4 * seed_auc
        print(f"[{name}] Seed {seed} -> LogLoss: {seed_ll:.5f} | AUC: {seed_auc:.5f} | Score: {seed_sc:.5f}")
        oof_accum += seed_oof / n_seeds
        test_accum += seed_test / n_seeds

    tot_ll = log_loss(y_true, oof_accum)
    tot_auc = roc_auc_score(y_true, oof_accum)
    tot_sc = 0.6 * (1.0 - tot_ll / 0.595) + 0.4 * tot_auc
    print(f"===> [{name} {n_seeds}-Seed Bagged ENSEMBLE] -> LogLoss: {tot_ll:.5f} | AUC: {tot_auc:.5f} | Score: {tot_sc:.5f} <===")
    return oof_accum, test_accum, tot_ll, tot_auc, tot_sc

print("\n--- Running 8-Model 3-Seed Bagged MetaMLP ---")
oof_8, test_8, ll_8, auc_8, sc_8 = train_and_eval(X_tr_8, X_te_8, seeds=[42, 2024, 777], name="8-Model MetaMLP")

print("\n--- Running 9-Model 3-Seed Bagged MetaMLP ---")
oof_9, test_9, ll_9, auc_9, sc_9 = train_and_eval(X_tr_9, X_te_9, seeds=[42, 2024, 777], name="9-Model MetaMLP")

# Select winner
if sc_9 >= sc_8:
    print(f"\nWinner: 9-Model MetaMLP (Score: {sc_9:.5f} vs {sc_8:.5f})")
    oof_champ = oof_9
    test_champ = test_9
    champ_name = "9-Model"
else:
    print(f"\nWinner: 8-Model MetaMLP (Score: {sc_8:.5f} vs {sc_9:.5f})")
    oof_champ = oof_8
    test_champ = test_8
    champ_name = "8-Model"

np.save(ROOT / 'oof_v18_grand_neural_meta.npy', oof_champ)
np.save(ROOT / 'test_v18_grand_neural_meta.npy', test_champ)

# Now, blend with previous best submission pQhY7h6L (sub_champion_v17_parabolic_optimum_top5.csv)
sub_pQhY = pd.read_csv(ROOT / 'submissions/sub_champion_v17_parabolic_optimum_top5.csv')['Target'].values

print(f"\n=== Submission Generation ===")
# Submission A: Pure Grand Neural Meta (100%)
sub_a = sub_template.copy()
sub_a['Target'] = test_champ
sub_a_path = ROOT / 'submissions/sub_world_breakthrough_v18_grand_meta.csv'
sub_a.to_csv(sub_a_path, index=False)
print(f"Generated {sub_a_path.name}: min={sub_a['Target'].min():.5f}, max={sub_a['Target'].max():.5f}, mean={sub_a['Target'].mean():.5f}")

# Submission B: Parabolic Optimal Synergy Blend
# 60% Grand Neural Meta + 40% pQhY7h6L (Current Record 0.740242)
sub_b = sub_template.copy()
sub_b['Target'] = 0.60 * test_champ + 0.40 * sub_pQhY
sub_b_path = ROOT / 'submissions/sub_champion_v18_grand_neural_optimum.csv'
sub_b.to_csv(sub_b_path, index=False)
print(f"Generated {sub_b_path.name}: min={sub_b['Target'].min():.5f}, max={sub_b['Target'].max():.5f}, mean={sub_b['Target'].mean():.5f}")

# Submission C: 50/50 Golden Synergy
sub_c = sub_template.copy()
sub_c['Target'] = 0.50 * test_champ + 0.50 * sub_pQhY
sub_c_path = ROOT / 'submissions/sub_world_breakthrough_v18_synergy_5050.csv'
sub_c.to_csv(sub_c_path, index=False)
print(f"Generated {sub_c_path.name}: min={sub_c['Target'].min():.5f}, max={sub_c['Target'].max():.5f}, mean={sub_c['Target'].mean():.5f}")

print("\nAll submissions verified and ready!")
