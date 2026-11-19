"""PyTorch Hybrid Temporal-Tabular Neural Network for Liquidity Stress Prediction.
Features:
- Sequential Branch: Bi-GRU + Attention over 6-month transaction history
- Tabular Branch: Dense Residual MLP with LayerNorm, Swish, Dropout, and Entity Embeddings
- GPU Accelerated via NVIDIA RTX 4050
"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, QuantileTransformer

from src.features_v4 import create_features_v4
from src.utils import evaluate_metrics

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

MONTHS = range(1, 7)
CHANNELS = [
    "daily_avg_bal", "deposit_total_value", "withdraw_total_value",
    "transfer_from_bank_total_value", "paybill_total_value",
    "deposit_volume", "withdraw_volume"
]


class TemporalTabularDataset(Dataset):
    def __init__(self, seq_data, tab_data, cat_data, labels=None):
        self.seq = torch.tensor(seq_data, dtype=torch.float32)
        self.tab = torch.tensor(tab_data, dtype=torch.float32)
        self.cat = torch.tensor(cat_data, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32) if labels is not None else None

    def __len__(self):
        return len(self.seq)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.seq[idx], self.tab[idx], self.cat[idx], self.labels[idx]
        return self.seq[idx], self.tab[idx], self.cat[idx]


class TemporalTabularNet(nn.Module):
    def __init__(self, seq_channels, tab_features, cat_cardinalities, embed_dim=16, hidden_dim=64):
        super().__init__()
        # 1. Entity Embeddings for categoricals
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, embed_dim) for card in cat_cardinalities
        ])
        total_embed_dim = len(cat_cardinalities) * embed_dim
        
        # 2. Sequential Branch (Bi-GRU across 6 months)
        self.seq_conv = nn.Sequential(
            nn.Conv1d(seq_channels, hidden_dim, kernel_size=2, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU()
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.seq_fc = nn.Linear(hidden_dim, 32)
        
        # 3. Tabular Dense Branch
        in_dim = tab_features + total_embed_dim
        self.tab_mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.2)
        )
        
        # 4. Fusion Classifier
        self.classifier = nn.Sequential(
            nn.Linear(32 + 64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1)
        )

    def forward(self, seq, tab, cat):
        # Embeddings
        embeds = [emb(cat[:, i]) for i, emb in enumerate(self.embeddings)]
        embed_cat = torch.cat(embeds, dim=1)
        
        # Sequential processing: seq shape is (B, 6, seq_channels) -> transpose to (B, channels, 6)
        x_seq = seq.transpose(1, 2)
        conv_out = self.seq_conv(x_seq).transpose(1, 2)
        gru_out, _ = self.gru(conv_out)
        seq_rep = self.seq_fc(gru_out[:, -1, :])  # take last hidden state
        
        # Tabular processing
        x_tab = torch.cat([tab, embed_cat], dim=1)
        tab_rep = self.tab_mlp(x_tab)
        
        # Fusion
        fused = torch.cat([seq_rep, tab_rep], dim=1)
        logits = self.classifier(fused).squeeze(-1)
        return logits


def extract_features(df):
    f = lambda c: df[c].values.astype(float)
    # Build 6-step temporal sequence
    seq_steps = []
    for m in range(1, 7):
        step_cols = [np.log1p(np.maximum(f(f"m{m}_{c}"), 0)) for c in CHANNELS]
        # Inflow, outflow, and net flow
        inn = f(f"m{m}_deposit_total_value") + f(f"m{m}_received_total_value") + f(f"m{m}_transfer_from_bank_total_value")
        out = f(f"m{m}_withdraw_total_value") + f(f"m{m}_paybill_total_value") + f(f"m{m}_merchantpay_total_value") + f(f"m{m}_mm_send_total_value")
        step_cols.append(np.log1p(np.maximum(inn, 0)))
        step_cols.append(np.log1p(np.maximum(out, 0)))
        step_cols.append((inn - out) / (f(f"m{m}_daily_avg_bal") + 1))
        seq_steps.append(np.column_stack(step_cols))
    seq_mat = np.stack(seq_steps, axis=1)  # (N, 6, channels)
    return seq_mat


print("Preparing data...", flush=True)
train_df = pd.read_csv("data/raw/Train.csv")
y = train_df["liquidity_stress_next_30d"].values

seq_mat = extract_features(train_df)
print(f"Sequential feature shape: {seq_mat.shape}")

# Categorical encodings
cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
cat_cards = []
cat_mats = []
for c in cats:
    codes, uniques = pd.factorize(train_df[c])
    cat_cards.append(len(uniques))
    cat_mats.append(codes)
cat_mat = np.column_stack(cat_mats)

# Build v4 tabular features
print("Generating tabular features v4...", flush=True)
tr_v4 = create_features_v4(train_df)
drop_cols = ["ID", "liquidity_stress_next_30d"] + cats
tab_cols = [c for c in tr_v4.columns if c not in drop_cols]
tab_mat = tr_v4[tab_cols].values
tab_mat = np.nan_to_num(tab_mat, nan=0.0, posinf=0.0, neginf=0.0)

# Run 1 fold test
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr_i, va_i in skf.split(tab_mat, y):
    scaler = QuantileTransformer(n_quantiles=1000, output_distribution='normal', random_state=42)
    tab_tr = scaler.fit_transform(tab_mat[tr_i])
    tab_va = scaler.transform(tab_mat[va_i])
    
    train_ds = TemporalTabularDataset(seq_mat[tr_i], tab_tr, cat_mat[tr_i], y[tr_i])
    val_ds = TemporalTabularDataset(seq_mat[va_i], tab_va, cat_mat[va_i], y[va_i])
    
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    
    model = TemporalTabularNet(
        seq_channels=seq_mat.shape[2],
        tab_features=tab_mat.shape[1],
        cat_cardinalities=cat_cards
    ).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
    
    print(f"\nTraining Neural Network on GPU ({device}) across 15 epochs...", flush=True)
    best_loss = 1e5
    best_preds = None
    t0 = time.time()
    
    for epoch in range(15):
        model.train()
        for s, t, c, target in train_loader:
            s, t, c, target = s.to(device), t.to(device), c.to(device), target.to(device)
            optimizer.zero_grad()
            logits = model(s, t, c)
            loss = criterion(logits, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
        scheduler.step()
        
        # Validation
        model.eval()
        val_preds_list = []
        with torch.no_grad():
            for s, t, c, target in val_loader:
                s, t, c = s.to(device), t.to(device), c.to(device)
                logits = model(s, t, c)
                probs = torch.sigmoid(logits)
                val_preds_list.append(probs.cpu().numpy())
                
        preds = np.concatenate(val_preds_list)
        loss, auc = evaluate_metrics(y[va_i], preds)
        proxy = 0.6 * (1 - loss / 0.595) + 0.4 * auc
        if loss < best_loss:
            best_loss = loss
            best_auc = auc
            best_preds = preds
        print(f"  Epoch {epoch+1:2d} | Val LogLoss: {loss:.5f} | Val ROC-AUC: {auc:.5f} | Proxy: {proxy:.5f}", flush=True)
        
    print(f"\nNN Fold 1 Best in {time.time()-t0:.1f}s -> LogLoss: {best_loss:.5f} | ROC-AUC: {best_auc:.5f} | Proxy: {0.6*(1-best_loss/0.595)+0.4*best_auc:.5f}")
    
    # Test blending NN with CatBoost v4 Fold 1!
    cb_oof = np.load("oof_v4/oof_cb.npy")
    cb_fold1 = cb_oof[va_i]
    ll_cb, auc_cb = evaluate_metrics(y[va_i], cb_fold1)
    print(f"CatBoost v4 Fold 1: LogLoss: {ll_cb:.5f} | ROC-AUC: {auc_cb:.5f}")
    
    for w_nn in [0.05, 0.10, 0.15, 0.20]:
        blend = (1 - w_nn) * cb_fold1 + w_nn * best_preds
        ll_b, auc_b = evaluate_metrics(y[va_i], blend)
        print(f"Blend (CatBoost + {w_nn*100:.0f}% NN) -> LogLoss: {ll_b:.5f} | ROC-AUC: {auc_b:.5f} | Proxy: {0.6*(1-ll_b/0.595)+0.4*auc_b:.5f}")
    break
