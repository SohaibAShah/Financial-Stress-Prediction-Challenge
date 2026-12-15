import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import log_loss, roc_auc_score

print("=== Testing Enhanced TabularResNet Fold 1 with QuantileTransformer ===")
data = np.load('data/processed/top250_data.npz')
X_num = data['X_tr_num']
X_cat = data['X_tr_cat'] # shape (40000, 1)
y = data['y_true']

print(f"X_num shape: {X_num.shape}, X_cat shape: {X_cat.shape}, y shape: {y.shape}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_num, y))

# Quantile transform
t0 = time.time()
qt = QuantileTransformer(output_distribution='normal', n_quantiles=2000, random_state=42, subsample=200000)
X_num_tr = qt.fit_transform(np.nan_to_num(X_num[trn_idx], nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float32)
X_num_val = qt.transform(np.nan_to_num(X_num[val_idx], nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float32)
print(f"QuantileTransformer fitted in {time.time()-t0:.2f}s")

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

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
            nn.Dropout(0.2)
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

x_tr_num_t = torch.tensor(X_num_tr, device=device)
x_tr_cat_t = torch.tensor(X_cat[trn_idx], dtype=torch.long, device=device)
y_tr_t = torch.tensor(y[trn_idx], dtype=torch.float32, device=device)

x_val_num_t = torch.tensor(X_num_val, device=device)
x_val_cat_t = torch.tensor(X_cat[val_idx], dtype=torch.long, device=device)
y_val = y[val_idx]

train_dataset = TensorDataset(x_tr_num_t, x_tr_cat_t, y_tr_t)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

model = TabularResNet(num_features=X_num_tr.shape[1]).to(device)
optimizer = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
criterion = nn.BCEWithLogitsLoss()

t_train = time.time()
best_ll = 1e5
best_preds = None

for epoch in range(1, 21):
    model.train()
    for batch_num, batch_cat, batch_y in train_loader:
        optimizer.zero_grad()
        out = model(batch_num, batch_cat)
        loss = criterion(out, batch_y)
        loss.backward()
        optimizer.step()
    scheduler.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(x_val_num_t, x_val_cat_t)
        val_probs = torch.sigmoid(val_logits).cpu().numpy()
    
    val_ll = log_loss(y_val, np.clip(val_probs, 1e-6, 1.0 - 1e-6))
    if val_ll < best_ll:
        best_ll = val_ll
        best_preds = val_probs

val_auc = roc_auc_score(y_val, best_preds)
score = 0.6 * (1.0 - best_ll / 0.595) + 0.4 * val_auc
print(f"Training completed in {time.time()-t_train:.1f}s")
print(f"Fold 1 Best -> Log Loss: {best_ll:.5f} | ROC-AUC: {val_auc:.5f} | Score: {score:.5f}")
