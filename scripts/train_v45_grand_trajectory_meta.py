import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
desktop_dir = Path('/mnt/c/Users/ASUS/Desktop/Zindi_Submissions')

print("=" * 80)
print("  TRAINING V45 GRAND TRAJECTORY NEURAL METAMLP ON RTX 4050 GPU  ")
print("=" * 80)

# 1. Load Data
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

# Load the top 13 base models (OOF & Test)
base_models = [
    'v18_grand_neural_meta',
    'v19_cb_multicat_3seed',
    'v24_te_catboost',
    'v24_te_lgb',
    'v34_cb6',
    'v34_cb5',
    'v34_lgb',
    'v34_xgb',
    'v27_cust_panel_cb',
    'v21_cb_temporal',
    'v18_cb_d7',
    'v33_cb_shocks',
    'v37_volatility_cb'
]

CLIP = 1e-5
X_meta_tr = []
X_meta_te = []
loaded_names = []

for m in base_models:
    oof_p = ROOT / f"oof_{m}.npy"
    test_p = ROOT / f"test_{m}.npy"
    if oof_p.is_file() and test_p.is_file():
        oof_arr = np.load(oof_p)
        test_arr = np.load(test_p)
        X_meta_tr.append(logit(np.clip(oof_arr, CLIP, 1.0 - CLIP)))
        X_meta_te.append(logit(np.clip(test_arr, CLIP, 1.0 - CLIP)))
        loaded_names.append(m)

X_meta_tr = np.column_stack(X_meta_tr)
X_meta_te = np.column_stack(X_meta_te)
print(f"Loaded {len(loaded_names)} state-of-the-art base models for meta-input.")

# 2. Extract Super-Trajectory and Volatility Signals
def compute_super_signals(df):
    bals = np.column_stack([df[f'm{m}_daily_avg_bal'].fillna(0).values for m in range(1, 7)])
    m123 = np.mean(bals[:, :3], axis=1)
    m456 = np.mean(bals[:, 3:], axis=1)
    # The -0.2885 correlation breakthrough feature!
    bal_trend_log_delta = (np.log1p(np.maximum(m123, 0)) - np.log1p(np.maximum(m456, 0)))[:, None]
    
    in_m = []
    for m in range(1, 7):
        in_i = (df[f'm{m}_deposit_total_value'].fillna(0) + 
                df[f'm{m}_received_total_value'].fillna(0) + 
                df[f'm{m}_transfer_from_bank_total_value'].fillna(0)).values
        in_m.append(in_i)
    in_mat = np.column_stack(in_m)
    in_cv = (np.std(in_mat, axis=1) / (np.mean(in_mat, axis=1) + 1.0))[:, None]
    bal_cv = (np.std(bals, axis=1) / (np.abs(np.mean(bals, axis=1)) + 1.0))[:, None]
    
    out_m1 = (df['m1_withdraw_total_value'].fillna(0) + 
              df['m1_paybill_total_value'].fillna(0) + 
              df['m1_merchantpay_total_value'].fillna(0) + 
              df['m1_mm_send_total_value'].fillna(0)).values
    net_ratio = ((in_m[0] - out_m1) / (in_m[0] + out_m1 + 1.0))[:, None]
    net_burn_m2 = ((out_m1 - in_m[0]) / (np.maximum(bals[:, 0], 0) + 1.0))[:, None]
    
    # Standardize scale
    def z_norm(arr):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return (arr - np.mean(arr, axis=0)) / (np.std(arr, axis=0) + 1e-4)
    
    return np.column_stack([
        z_norm(bal_trend_log_delta),
        z_norm(in_cv),
        z_norm(bal_cv),
        z_norm(net_ratio),
        z_norm(net_burn_m2)
    ])

super_tr = compute_super_signals(train)
super_te = compute_super_signals(test)

seg_cats = ['HVC', 'LVC', 'MVC']
seg_tr = pd.get_dummies(pd.Categorical(train['segment'], categories=seg_cats), drop_first=True, dtype=float).values
seg_te = pd.get_dummies(pd.Categorical(test['segment'], categories=seg_cats), drop_first=True, dtype=float).values

med_arpu = train['arpu'].median()
arpu_tr = ((np.log1p(train['arpu'].fillna(med_arpu).values) - 9.0) / 2.0)[:, None]
arpu_te = ((np.log1p(test['arpu'].fillna(med_arpu).values) - 9.0) / 2.0)[:, None]

act_tr = (train['x_90_d_activity_rate'].fillna(0).values)[:, None]
act_te = (test['x_90_d_activity_rate'].fillna(0).values)[:, None]

X_tr_full = np.column_stack([X_meta_tr, super_tr, seg_tr, arpu_tr, act_tr]).astype(np.float32)
X_te_full = np.column_stack([X_meta_te, super_te, seg_te, arpu_te, act_te]).astype(np.float32)

print(f"Total Meta-Feature Matrix Shape: Train={X_tr_full.shape}, Test={X_te_full.shape}")

# 3. PyTorch Deep MetaMLP Architecture
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using compute device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

class GrandMetaMLP(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(16, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def comp_score(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    ll = log_loss(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    return score, ll, auc

def match_prior(p, target_mean=0.15235):
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    def fn(b):
        return expit(z - b).mean() - target_mean
    res = root_scalar(fn, bracket=[-1.0, 1.0])
    return expit(z - res.root)

# 4. Multi-Seed 5-Fold Training
seeds = [42, 2024, 777, 999]
oof_total = np.zeros(len(y_true))
test_total = np.zeros(len(X_te_full))

t_start = time.time()
for s_idx, seed in enumerate(seeds):
    torch.manual_seed(seed)
    np.random.seed(seed)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    seed_oof = np.zeros(len(y_true))
    seed_test = np.zeros(len(X_te_full))
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr_full, y_true)):
        x_tr_t = torch.tensor(X_tr_full[trn_idx], device=device)
        y_tr_t = torch.tensor(y_true[trn_idx], dtype=torch.float32, device=device)
        x_val_t = torch.tensor(X_tr_full[val_idx], device=device)
        x_te_t = torch.tensor(X_te_full, device=device)
        
        train_ds = TensorDataset(x_tr_t, y_tr_t)
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
        
        model = GrandMetaMLP(X_tr_full.shape[1]).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=16)
        criterion = nn.BCEWithLogitsLoss()
        
        best_loss = 1e9
        best_preds_val = None
        best_preds_te = None
        
        for ep in range(16):
            model.train()
            for bx, by in train_loader:
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
            scheduler.step()
            
            model.eval()
            with torch.no_grad():
                val_out = model(x_val_t)
                val_prob = torch.sigmoid(val_out).cpu().numpy()
                te_out = model(x_te_t)
                te_prob = torch.sigmoid(te_out).cpu().numpy()
                
            val_loss = log_loss(y_true[val_idx], np.clip(val_prob, 1e-6, 1.0 - 1e-6))
            if val_loss < best_loss:
                best_loss = val_loss
                best_preds_val = val_prob
                best_preds_te = te_prob
                
        seed_oof[val_idx] = best_preds_val
        seed_test += best_preds_te / 5.0
        
    s_sc, s_ll, s_auc = comp_score(y_true, seed_oof)
    print(f"Seed {seed} (OOF) -> Score: {s_sc:.5f} | LogLoss: {s_ll:.5f} | ROC-AUC: {s_auc:.5f}")
    oof_total += seed_oof / len(seeds)
    test_total += seed_test / len(seeds)

tot_sc, tot_ll, tot_auc = comp_score(y_true, oof_total)
print("=" * 80)
print(f"V45 4-SEED GRAND TRAJECTORY METAMLP OVERALL OOF:")
print(f"  OOF Log Loss:        {tot_ll:.5f}")
print(f"  OOF ROC-AUC:         {tot_auc:.5f}")
print(f"  OOF Score:           {tot_sc:.5f}")
print(f"  Training Time:       {time.time()-t_start:.1f}s")
print("=" * 80)

np.save(ROOT / 'oof_v45_grand_trajectory_meta.npy', oof_total)
np.save(ROOT / 'test_v45_grand_trajectory_meta.npy', test_total)
print("Saved oof_v45_grand_trajectory_meta.npy and test_v45_grand_trajectory_meta.npy")

# Now generate the V45 Grand Breakthrough Submissions!
p_gmoc3 = pd.read_csv(ROOT / 'submissions/sub_apex_v41_golden_synergy_sp3_akt.csv')['Target'].values # GMoc3: 0.740333095
p_vedu  = pd.read_csv(ROOT / 'submissions/sub_apex_v44_dual_record_gmoc3_sp3.csv')['Target'].values    # vEdU:  0.740332983
p_v45_cal = match_prior(test_total, 0.15235)

z_gmoc3 = logit(np.clip(p_gmoc3, 1e-6, 1.0 - 1e-6))
z_vedu  = logit(np.clip(p_vedu, 1e-6, 1.0 - 1e-6))
z_v45   = logit(np.clip(p_v45_cal, 1e-6, 1.0 - 1e-6))

# Synergy 1: 90% GMoc3 + 10% V45 Trajectory
z_syn_9010 = 0.90 * z_gmoc3 + 0.10 * z_v45
p_syn_9010 = match_prior(expit(z_syn_9010), 0.15235)

# Synergy 2: 85% GMoc3 + 15% V45 Trajectory
z_syn_8515 = 0.85 * z_gmoc3 + 0.15 * z_v45
p_syn_8515 = match_prior(expit(z_syn_8515), 0.15235)

# Synergy 3: 45% GMoc3 + 45% vEdU + 10% V45 Trajectory
z_syn_tri = 0.45 * z_gmoc3 + 0.45 * z_vedu + 0.10 * z_v45
p_syn_tri = match_prior(expit(z_syn_tri), 0.15235)

# Pure calibrated V45
p_v45_pure = p_v45_cal

candidates = [
    ("sub_apex_v45_trajectory_synergy_w9010.csv", p_syn_9010, "V45 Synergy: 90% GMoc3 + 10% V45 Trajectory MetaMLP"),
    ("sub_apex_v45_trajectory_synergy_w8515.csv", p_syn_8515, "V45 Synergy: 85% GMoc3 + 15% V45 Trajectory MetaMLP"),
    ("sub_apex_v45_tri_record_trajectory_w454510.csv", p_syn_tri, "Tri-Record: 45% GMoc3 + 45% vEdU + 10% V45 Trajectory"),
    ("sub_apex_v45_pure_trajectory_meta.csv", p_v45_pure, "Pure V45 Trajectory MetaMLP (Calibrated to 0.15235)"),
]

print("\n" + "=" * 100)
print(f"{'Filename':48s} | {'Mean':7s} | {'Min':8s} | {'Max':8s} | {'Corr vs GMoc3':14s}")
print("-" * 100)

for filename, p, desc in candidates:
    assert len(p) == 30000
    assert not np.isnan(p).any()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert abs(p.mean() - 0.15235) < 1e-5
    
    corr = np.corrcoef(p, p_gmoc3)[0, 1]
    print(f"{filename:48s} | {p.mean():.5f} | {p.min():.6f} | {p.max():.6f} | {corr:14.7f}")
    
    pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(ROOT / 'submissions' / filename, index=False)
    pd.DataFrame({'ID': test_ids, 'Target': p}).to_csv(desktop_dir / filename, index=False)
    print(f" -> Exported to Desktop: {desktop_dir / filename}")
    print(f"    Strategy: {desc}\n")

print("=" * 100)
print("V45 GRAND TRAJECTORY SUBMISSIONS GENERATED AND EXPORTED TO DESKTOP!")
