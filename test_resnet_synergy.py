import numpy as np, time
import torch, torch.nn as nn, torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, roc_auc_score

data = np.load('data/processed/top250_data.npz')
X_num = data['X_tr_num']
X_cat = data['X_tr_cat'].astype(float)
X = np.column_stack([X_num, X_cat])
y = data['y_true']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device, torch.cuda.get_device_name(0))

class TabularResNet(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.25)
        )
        self.block1 = nn.Sequential(
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128)
        )
        self.act1 = nn.SiLU()
        self.head = nn.Sequential(
            nn.Linear(128, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        h = self.input_layer(x)
        h = self.act1(h + self.block1(h))
        return self.head(h).squeeze(-1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X, y))

scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(np.nan_to_num(X[trn_idx], nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float32)
X_val_sc = scaler.transform(np.nan_to_num(X[val_idx], nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float32)

x_tr = torch.tensor(X_tr_sc, device=device)
y_tr = torch.tensor(y[trn_idx], dtype=torch.float32, device=device)
x_val = torch.tensor(X_val_sc, device=device)
y_val = y[val_idx]

seeds = [42, 100, 2024]
bagged_preds = np.zeros(len(val_idx))

t0 = time.time()
for s in seeds:
    torch.manual_seed(s)
    net = TabularResNet(X.shape[1]).to(device)
    opt = optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16)
    crit = nn.BCEWithLogitsLoss()
    
    n_samples = len(trn_idx)
    batch_size = 256
    best_ll = 1e5
    best_p = None
    
    for epoch in range(16):
        net.train()
        perm = torch.randperm(n_samples, device=device)
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i+batch_size]
            opt.zero_grad()
            loss = crit(net(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()
        
        net.eval()
        with torch.no_grad():
            preds = torch.sigmoid(net(x_val)).cpu().numpy()
        ll = log_loss(y_val, np.clip(preds, 1e-6, 1-1e-6))
        if ll < best_ll:
            best_ll = ll
            best_p = preds
    bagged_preds += best_p / len(seeds)

bagged_ll = log_loss(y_val, np.clip(bagged_preds, 1e-6, 1-1e-6))
bagged_auc = roc_auc_score(y_val, bagged_preds)
score = 0.6 * (1.0 - bagged_ll / 0.595) + 0.4 * bagged_auc
print(f"3-Seed Bagged Fold 1 in {time.time()-t0:.1f}s -> LL: {bagged_ll:.5f} | AUC: {bagged_auc:.5f} | Score: {score:.5f}")

# Check correlation with GBDTs on val_idx
cb_d6 = np.load('oof_v12/oof_cb_d6.npy')[val_idx]
lgb = np.load('oof_v12/oof_lgb.npy')[val_idx]
xgb = np.load('oof_v12/oof_xgb.npy')[val_idx]
pQh = np.load('oof_v18_grand_neural_meta.npy')[val_idx]

print(f"Correlation with CatBoost d6 : {np.corrcoef(bagged_preds, cb_d6)[0,1]:.4f}")
print(f"Correlation with LightGBM    : {np.corrcoef(bagged_preds, lgb)[0,1]:.4f}")
print(f"Correlation with XGBoost     : {np.corrcoef(bagged_preds, xgb)[0,1]:.4f}")
print(f"Correlation with Grand Neural: {np.corrcoef(bagged_preds, pQh)[0,1]:.4f}")

# Try 90% pQh + 10% TabularResNet on Fold 1
blend_fold1 = 0.90 * pQh + 0.10 * bagged_preds
b_ll = log_loss(y_val, np.clip(blend_fold1, 1e-6, 1-1e-6))
b_auc = roc_auc_score(y_val, blend_fold1)
b_sc = 0.6 * (1.0 - b_ll / 0.595) + 0.4 * b_auc
p_ll = log_loss(y_val, np.clip(pQh, 1e-6, 1-1e-6))
p_auc = roc_auc_score(y_val, pQh)
p_sc = 0.6 * (1.0 - p_ll / 0.595) + 0.4 * p_auc

print(f"Baseline Grand Neural Fold 1: LL: {p_ll:.5f} | AUC: {p_auc:.5f} | Score: {p_sc:.5f}")
print(f"Blended (90/10) Fold 1       : LL: {b_ll:.5f} | AUC: {b_auc:.5f} | Score: {b_sc:.5f}")
print(f"Delta on Fold 1: Score {b_sc - p_sc:+.6f} | LogLoss {b_ll - p_ll:+.6f}")
