"""
V23 TABULAR RESNET PIPELINE
- Deep continuous tabular neural network with QuantileTransformer (RankGauss) normalization
- Entity embedding for categorical features
- Multi-residual skip connections (BatchNorm1d, SiLU, Dropout)
- 5-Fold Stratified K-Fold CV with 3-seed bagging (42, 100, 2024)
- Generates high-diversity non-tree predictions: oof_v23_tabular_resnet.npy & test_v23_tabular_resnet.npy
"""
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import log_loss, roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

print("=" * 70, flush=True)
print(" V23 TABULAR RESNET 5-FOLD DEEP NEURAL NETWORK PIPELINE ", flush=True)
print("=" * 70, flush=True)

# 1. Load Data
t0 = time.time()
data = np.load(ROOT / 'data/processed/top250_data.npz')
X_tr_num = np.nan_to_num(data['X_tr_num'], nan=0.0, posinf=0.0, neginf=0.0)
X_te_num = np.nan_to_num(data['X_te_num'], nan=0.0, posinf=0.0, neginf=0.0)
X_tr_cat = data['X_tr_cat'] # shape (40000, 1)
X_te_cat = data['X_te_cat'] # shape (30000, 1)
y_true = data['y_true']
test_df = pd.read_csv(ROOT / 'data/raw/Test.csv')
test_ids = test_df['ID'].values

print(f"Loaded top250 data in {time.time()-t0:.1f}s | Train num: {X_tr_num.shape}, Test num: {X_te_num.shape}", flush=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using compute device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

# 2. Model Architecture
class ResBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim)
        )
        self.shortcut = nn.Identity() if in_dim == out_dim else nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim)
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.shortcut(x) + self.block(x))

class TabularResNet(nn.Module):
    def __init__(self, num_features, cat_cardinality=16, cat_emb_dim=4):
        super().__init__()
        self.emb = nn.Embedding(cat_cardinality, cat_emb_dim)
        in_dim = num_features + cat_emb_dim
        
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.25)
        )
        self.res1 = ResBlock(256, 256, dropout=0.2)
        self.res2 = ResBlock(256, 128, dropout=0.2)
        
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1)
        )

    def forward(self, x_num, x_cat):
        cat_emb = self.emb(x_cat).squeeze(1)
        x = torch.cat([x_num, cat_emb], dim=1)
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)

# 3. Training Loop
n_splits = 5
seeds = [42, 100, 2024]
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

oof_preds = np.zeros(len(y_true), dtype=np.float64)
test_preds = np.zeros(len(test_ids), dtype=np.float64)

epochs = 18
batch_size = 256

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_tr_num, y_true)):
    f_num = fold + 1
    print(f"\n--- Fold {f_num} / {n_splits} ---", flush=True)
    t_f = time.time()
    
    # Fit QuantileTransformer on train fold only
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=2000, random_state=42, subsample=200000)
    x_tr_num_scaled = qt.fit_transform(X_tr_num[trn_idx]).astype(np.float32)
    x_val_num_scaled = qt.transform(X_tr_num[val_idx]).astype(np.float32)
    x_te_num_scaled = qt.transform(X_te_num).astype(np.float32)
    
    # Tensors
    x_tr_num_t = torch.tensor(x_tr_num_scaled, device=device)
    x_tr_cat_t = torch.tensor(X_tr_cat[trn_idx], dtype=torch.long, device=device)
    y_tr_t = torch.tensor(y_true[trn_idx], dtype=torch.float32, device=device)
    
    x_val_num_t = torch.tensor(x_val_num_scaled, device=device)
    x_val_cat_t = torch.tensor(X_tr_cat[val_idx], dtype=torch.long, device=device)
    y_val = y_true[val_idx]
    
    x_te_num_t = torch.tensor(x_te_num_scaled, device=device)
    x_te_cat_t = torch.tensor(X_te_cat, dtype=torch.long, device=device)
    
    fold_val_preds = np.zeros(len(val_idx), dtype=np.float64)
    fold_test_preds = np.zeros(len(test_ids), dtype=np.float64)
    
    for seed in seeds:
        torch.manual_seed(seed + fold * 37)
        np.random.seed(seed + fold * 37)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + fold * 37)
            
        train_dataset = TensorDataset(x_tr_num_t, x_tr_cat_t, y_tr_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        model = TabularResNet(num_features=x_tr_num_scaled.shape[1]).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.BCEWithLogitsLoss()
        
        best_val_ll = 1e5
        best_val_probs = None
        best_model_state = None
        
        for ep in range(1, epochs + 1):
            model.train()
            for b_num, b_cat, b_y in train_loader:
                optimizer.zero_grad()
                out = model(b_num, b_cat)
                loss = criterion(out, b_y)
                loss.backward()
                optimizer.step()
            scheduler.step()
            
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val_num_t, x_val_cat_t)
                val_probs = torch.sigmoid(val_logits).cpu().numpy()
            
            val_ll = log_loss(y_val, np.clip(val_probs, 1e-6, 1.0 - 1e-6))
            if val_ll < best_val_ll:
                best_val_ll = val_ll
                best_val_probs = val_probs
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                
        # Inference with best model state on test
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
        model.eval()
        with torch.no_grad():
            test_logits = model(x_te_num_t, x_te_cat_t)
            test_probs = torch.sigmoid(test_logits).cpu().numpy()
            
        fold_val_preds += best_val_probs / len(seeds)
        fold_test_preds += test_probs / len(seeds)
        
    oof_preds[val_idx] = fold_val_preds
    test_preds += fold_test_preds / n_splits
    
    f_ll = log_loss(y_val, np.clip(fold_val_preds, 1e-6, 1.0 - 1e-6))
    f_auc = roc_auc_score(y_val, fold_val_preds)
    f_sc = 0.6 * (1.0 - f_ll / 0.595) + 0.4 * f_auc
    print(f"  Fold {f_num} Bagged ({len(seeds)} Seeds) -> LogLoss: {f_ll:.5f} | ROC-AUC: {f_auc:.5f} | Score: {f_sc:.5f} ({time.time()-t_f:.1f}s)", flush=True)

# 4. Overall Evaluation
tot_ll = log_loss(y_true, np.clip(oof_preds, 1e-6, 1.0 - 1e-6))
tot_auc = roc_auc_score(y_true, oof_preds)
tot_sc = 0.6 * (1.0 - tot_ll / 0.595) + 0.4 * tot_auc

print("\n" + "=" * 70, flush=True)
print(f"V23 TABULAR RESNET 5-FOLD OVERALL RESULTS:", flush=True)
print(f"  OOF LogLoss        : {tot_ll:.5f}", flush=True)
print(f"  OOF ROC-AUC        : {tot_auc:.5f}", flush=True)
print(f"  Competition Score  : {tot_sc:.5f}", flush=True)
print(f"  Test Predictions   : min={test_preds.min():.5f}, max={test_preds.max():.5f}, mean={test_preds.mean():.5f}", flush=True)
print("=" * 70, flush=True)

# Save arrays
np.save(ROOT / 'oof_v23_tabular_resnet.npy', oof_preds)
np.save(ROOT / 'test_v23_tabular_resnet.npy', test_preds)
print("Saved oof_v23_tabular_resnet.npy and test_v23_tabular_resnet.npy successfully!", flush=True)
