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
print("  TRAINING V38 GRAND NEURAL METAMLP WITH 14 MODELS + VOLATILITY SIGNALS  ")
print("=" * 80)

# 1. Load Data
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values
test_ids = test['ID'].values

# Load the top base models (OOF & Test)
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
print(f"Loaded {len(loaded_names)} state-of-the-art models for meta-input.")

# 2. Add Key Macro & Volatility Conditioning Signals
seg_cats = ['HVC', 'LVC', 'MVC']
seg_tr = pd.get_dummies(pd.Categorical(train['segment'], categories=seg_cats), drop_first=True, dtype=float).values
seg_te = pd.get_dummies(pd.Categorical(test['segment'], categories=seg_cats), drop_first=True, dtype=float).values

med_arpu = train['arpu'].median()
arpu_tr = ((np.log1p(train['arpu'].fillna(med_arpu).values) - 9.0) / 2.0)[:, None]
arpu_te = ((np.log1p(test['arpu'].fillna(med_arpu).values) - 9.0) / 2.0)[:, None]

act_tr = (train['x_90_d_activity_rate'].fillna(0).values)[:, None]
act_te = (test['x_90_d_activity_rate'].fillna(0).values)[:, None]

# Compute Net Cashflow Ratio & CV
def get_vol_signals(df):
    in_m = []
    for i in range(1, 7):
        in_i = df[f'm{i}_deposit_total_value'].fillna(0).values + df[f'm{i}_received_total_value'].fillna(0).values + df[f'm{i}_transfer_from_bank_total_value'].fillna(0).values
        in_m.append(in_i)
    in_mat = np.column_stack(in_m)
    in_cv = (np.std(in_mat, axis=1) / (np.mean(in_mat, axis=1) + 1.0))[:, None]
    
    bals = [df[f'm{i}_daily_avg_bal'].fillna(0).values for i in range(1, 7)]
    bal_mat = np.column_stack(bals)
    bal_cv = (np.std(bal_mat, axis=1) / (np.abs(np.mean(bal_mat, axis=1)) + 1.0))[:, None]
    
    out_m1 = df['m1_withdraw_total_value'].fillna(0).values + df['m1_paybill_total_value'].fillna(0).values + df['m1_merchantpay_total_value'].fillna(0).values + df['m1_mm_send_total_value'].fillna(0).values
    in_m1 = in_m[0]
    net_ratio = ((in_m1 - out_m1) / (in_m1 + out_m1 + 1.0))[:, None]
    
    return np.column_stack([in_cv, bal_cv, net_ratio])

vol_tr = get_vol_signals(train)
vol_te = get_vol_signals(test)

X_tr_full = np.column_stack([X_meta_tr, seg_tr, arpu_tr, act_tr, vol_tr]).astype(np.float32)
X_te_full = np.column_stack([X_meta_te, seg_te, arpu_te, act_te, vol_te]).astype(np.float32)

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
        train_ld = DataLoader(train_ds, batch_size=256, shuffle=True)
        
        model = GrandMetaMLP(X_tr_full.shape[1]).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=16)
        criterion = nn.BCEWithLogitsLoss()
        
        best_val_ll = 1e5
        best_val_preds = None
        best_te_preds = None
        
        for epoch in range(16):
            model.train()
            for bx, by in train_ld:
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
            scheduler.step()
            
            model.eval()
            with torch.no_grad():
                val_out = torch.sigmoid(model(x_val_t)).cpu().numpy()
                te_out = torch.sigmoid(model(x_te_t)).cpu().numpy()
            
            val_ll = log_loss(y_true[val_idx], np.clip(val_out, 1e-6, 1.0 - 1e-6))
            if val_ll < best_val_ll:
                best_val_ll = val_ll
                best_val_preds = val_out
                best_te_preds = te_out
                
        seed_oof[val_idx] = best_val_preds
        seed_test += best_te_preds / 5.0
        
    s_seed, ll_seed, auc_seed = comp_score(y_true, seed_oof)
    print(f"Seed {seed} OOF: Score={s_seed:.5f} | LogLoss={ll_seed:.5f} | ROC-AUC={auc_seed:.5f}")
    oof_total += seed_oof / len(seeds)
    test_total += seed_test / len(seeds)

s_final, ll_final, auc_final = comp_score(y_true, oof_total)
print("\n" + "=" * 80)
print(f"V38 GRAND NEURAL METAMLP (4-SEED BAGGED) COMPLETED IN {time.time()-t_start:.1f}s")
print(f"OOF Score: {s_final:.5f} | LogLoss: {ll_final:.5f} | ROC-AUC: {auc_final:.5f}")
print("=" * 80)

# Save OOF and Test
np.save(ROOT / 'oof_v38_grand_neural_meta.npy', oof_total)
np.save(ROOT / 'test_v38_grand_neural_meta.npy', test_total)

# Prior Calibration strictly to 0.15235
test_cal = match_prior(test_total, 0.15235)

# Save pure submission
out_pure = 'sub_apex_v38_grand_neural_meta_calibrated.csv'
sub_pure = pd.DataFrame({'ID': test_ids, 'Target': test_cal})
sub_pure.to_csv(ROOT / 'submissions' / out_pure, index=False)
sub_pure.to_csv(desktop_dir / out_pure, index=False)
print(f"Exported: {desktop_dir / out_pure}")

# Load Personal Best (XtV4VAP8)
p_pb = pd.read_csv(ROOT / 'submissions/sub_apex_v31_asymmetric_apex_w6040.csv')['Target'].values
corr = np.corrcoef(test_cal, p_pb)[0, 1]
print(f"Correlation with PB (XtV4VAP8): {corr:.6f}")

# Generate Synergy Blends: 95/05, 90/10, 85/15
z_pb = logit(np.clip(p_pb, 1e-6, 1.0 - 1e-6))
z_v38 = logit(np.clip(test_cal, 1e-6, 1.0 - 1e-6))

for w in [0.95, 0.90, 0.85]:
    z_blend = w * z_pb + (1.0 - w) * z_v38
    p_blend = match_prior(expit(z_blend), 0.15235)
    blend_name = f'sub_apex_v38_synergy_w{int(w*100)}_{int((1-w)*100)}.csv'
    sub_b = pd.DataFrame({'ID': test_ids, 'Target': p_blend})
    sub_b.to_csv(ROOT / 'submissions' / blend_name, index=False)
    sub_b.to_csv(desktop_dir / blend_name, index=False)
    print(f"Generated {blend_name} (Corr vs PB: {np.corrcoef(p_blend, p_pb)[0, 1]:.6f})")

print("\nALL V38 FILES GENERATED AND READY ON DESKTOP!")
