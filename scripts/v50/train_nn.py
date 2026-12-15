"""V50 neural models for stack diversity. 5-fold x N seeds, epoch chosen on an inner 10% slice (outer fold never used).
  --arch tabm : TabM-style k-member MLP with piecewise-linear feature embeddings on raw monthly + block features
  --arch seq  : month-sequence encoder (conv + attention over m1..m6) joined with static features, k-member head
Output: oof_v50/{oof,test}_<tag>.npy and runs/v50_<tag>_<time>/record.json"""
import argparse, copy, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/v49'))
from block_features import block_features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--arch', choices=['tabm', 'seq'], required=True); ap.add_argument('--tag', required=True)
ap.add_argument('--seeds', default='42,2024,777'); ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--k', type=int, default=32); ap.add_argument('--width', type=int, default=256)
ap.add_argument('--bins', type=int, default=24); ap.add_argument('--emb', type=int, default=8)
ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--wd', type=float, default=0.02)
ap.add_argument('--drop', type=float, default=0.15); ap.add_argument('--batch', type=int, default=256)
ap.add_argument('--epochs', type=int, default=100); ap.add_argument('--patience', type=int, default=12)
a = ap.parse_args(); dev = 'cuda'; T = 'liquidity_stress_next_30d'

tr = pd.read_csv(ROOT / 'data/raw/Train.csv'); te = pd.read_csv(ROOT / 'data/raw/Test.csv'); y = tr[T].values
full = pd.concat([tr.drop(columns=[T]), te], ignore_index=True); n = len(tr)
metrics = sorted({c[3:] for c in full.columns if c.startswith('m1_')})
slog = lambda v: np.sign(v) * np.log1p(np.abs(v))
raw = slog(np.stack([full[[f'm{m}_{c}' for c in metrics]].fillna(0).values for m in range(1, 7)], 1).astype(np.float64))  # N,6,29
cats = pd.get_dummies(full[['gender', 'region', 'smartphone', 'segment', 'earning_pattern']].astype(str)).values.astype(np.float32)
static = np.column_stack([slog(full['arpu'].fillna(0).values), full['age'].fillna(0).values, full['x_90_d_activity_rate'].fillna(0).values])
block = block_features(full).replace([np.inf, -np.inf], np.nan).fillna(0).values

def month_flows(m):
    s = lambda names: sum(full[f'm{m}_{c}_total_value'].fillna(0).values for c in names)
    inn = s(['deposit', 'received', 'transfer_from_bank']); out = s(['withdraw', 'mm_send', 'paybill', 'merchantpay'])
    bal = full[f'm{m}_daily_avg_bal'].fillna(0).values
    return np.stack([slog(inn), slog(out), slog(inn) - slog(out), slog(bal) - slog(out), slog(bal) - slog(inn)], 1)

derived = np.stack([month_flows(m) for m in range(1, 7)], 1)  # N,6,5
seq = np.concatenate([raw, derived], 2).astype(np.float32)

if a.arch == 'tabm':
    num = np.column_stack([seq.reshape(len(full), -1), static, block]).astype(np.float32)
else:
    num = np.column_stack([static, block]).astype(np.float32)
num = num[:, num.std(0) > 0]
# unsupervised scaling and quantile bin edges (train + test, no labels)
q = np.quantile(num, np.linspace(0, 1, a.bins + 1), axis=0).T.astype(np.float32)  # F,bins+1
mu, sd = num.mean(0), num.std(0) + 1e-6
Z = np.clip((num - mu) / sd, -6, 6).astype(np.float32)
seq = ((seq - seq.mean((0, 1))) / (seq.std((0, 1)) + 1e-6)).clip(-6, 6)
NUM = torch.tensor(num, device=dev); ZT = torch.tensor(Z, device=dev); CAT = torch.tensor(cats, device=dev)
SEQ = torch.tensor(seq, device=dev); Y = torch.tensor(y, dtype=torch.float32, device=dev)
Q = torch.tensor(q, device=dev); LO = Q[:, :-1]; WID = (Q[:, 1:] - Q[:, :-1]).clamp_min(1e-6)


class PLE(nn.Module):
    """x -> concat(scaled x, relu(linear(piecewise-linear encoding))) per feature."""
    def __init__(self, nf):
        super().__init__()
        self.w = nn.Parameter(torch.randn(nf, a.bins, a.emb) / a.bins ** 0.5); self.b = nn.Parameter(torch.zeros(nf, a.emb))
        self.out_dim = nf * (a.emb + 1)
    def forward(self, idx):
        e = ((NUM[idx][:, :, None] - LO) / WID).clamp(0, 1)
        h = F.relu(torch.einsum('nfb,fbe->nfe', e, self.w) + self.b)
        return torch.cat([ZT[idx], h.flatten(1)], 1)


class BELinear(nn.Module):
    """Shared weight with per-member input/output scaling and bias (BatchEnsemble)."""
    def __init__(self, i, o, k, first):
        super().__init__()
        self.lin = nn.Linear(i, o, bias=False)
        r = torch.randint(0, 2, (k, i)).float() * 2 - 1 if first else torch.ones(k, i)
        self.r = nn.Parameter(r); self.s = nn.Parameter(torch.ones(k, o)); self.b = nn.Parameter(torch.zeros(k, o))
    def forward(self, x):  # N,k,i
        return self.lin(x * self.r) * self.s + self.b


class Head(nn.Module):
    def __init__(self, i, k, w):
        super().__init__()
        self.k = k
        self.l = nn.ModuleList([BELinear(i, w, k, True), BELinear(w, w, k, False), BELinear(w, w // 2, k, False)])
        self.out = nn.Parameter(torch.randn(k, w // 2) / (w // 2) ** 0.5); self.ob = nn.Parameter(torch.full((k,), -1.7))
    def forward(self, x):
        x = x[:, None, :].expand(-1, self.k, -1)
        for layer in self.l:
            x = F.dropout(F.silu(layer(x)), a.drop, self.training)
        return (x * self.out).sum(-1) + self.ob  # N,k


class TabM(nn.Module):
    def __init__(self):
        super().__init__()
        self.ple = PLE(NUM.shape[1]); self.head = Head(self.ple.out_dim + CAT.shape[1], a.k, a.width)
    def forward(self, idx):
        return self.head(torch.cat([self.ple(idx), CAT[idx]], 1))


class SeqNet(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        c = SEQ.shape[2]
        self.inp = nn.Linear(c, d); self.pos = nn.Parameter(torch.randn(6, d) * 0.02)
        self.conv = nn.ModuleList([nn.Conv1d(d, d, 3, padding=1) for _ in range(2)])
        self.enc = nn.TransformerEncoderLayer(d, 4, d * 2, a.drop, activation='gelu', batch_first=True, norm_first=True)
        self.ple = PLE(NUM.shape[1])
        self.head = Head(self.ple.out_dim + CAT.shape[1] + 6 * d + 2 * d, a.k, a.width)
    def forward(self, idx):
        h = self.inp(SEQ[idx]) + self.pos
        for cv in self.conv:
            h = h + F.dropout(F.gelu(cv(h.transpose(1, 2))).transpose(1, 2), a.drop, self.training)
        h = self.enc(h)
        s = torch.cat([h.flatten(1), h.mean(1), h.amax(1)], 1)
        return self.head(torch.cat([self.ple(idx), CAT[idx], s], 1))


@torch.no_grad()
def predict(m, idx):
    m.eval()
    return torch.cat([torch.sigmoid(m(b)).mean(1) for b in idx.split(1024)]).cpu().numpy().astype(np.float64)


def train_one(fit_i, es_i, seed):
    torch.manual_seed(seed); m = (TabM() if a.arch == 'tabm' else SeqNet()).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd, fused=True)
    fit_t = torch.tensor(fit_i, device=dev); es_t = torch.tensor(es_i, device=dev)
    steps = len(fit_i) // a.batch; best, state, bad = 9.0, None, 0
    # exponential moving average of weights smooths the epoch-to-epoch noise
    ema = copy.deepcopy(m)
    for ep in range(a.epochs):
        m.train(); perm = fit_t[torch.randperm(len(fit_t), device=dev)]
        for s in range(steps):
            b = perm[s * a.batch:(s + 1) * a.batch]
            warm = min(1.0, (ep * steps + s + 1) / (3 * steps))
            for g in opt.param_groups:
                g['lr'] = a.lr * warm
            out = m(b); loss = F.binary_cross_entropy_with_logits(out, Y[b][:, None].expand_as(out))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            with torch.no_grad():
                d = min(0.99, (ep * steps + s) / (ep * steps + s + 50))
                torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - d)
        ll = log_loss(y[es_i], np.clip(predict(ema, es_t), 1e-7, 1 - 1e-7))
        if ll < best - 1e-5:
            best, state, bad = ll, copy.deepcopy(ema.state_dict()), 0
        else:
            bad += 1
        if bad >= a.patience:
            break
    ema.load_state_dict(state)
    return ema, ep + 1 - bad


(ROOT / 'oof_v50').mkdir(exist_ok=True)
test_t = torch.arange(n, len(full), device=dev); oofs, tests, per_seed, t0 = [], [], [], time.time()
print(a, 'numeric features', NUM.shape[1], flush=True)
for s in [int(v) for v in a.seeds.split(',')]:
    oof = np.zeros(n); tst = np.zeros(len(te))
    for f, (tri, vai) in enumerate(StratifiedKFold(a.folds, shuffle=True, random_state=s).split(Z[:n], y)):
        fit_i, es_i = train_test_split(tri, test_size=0.1, stratify=y[tri], random_state=s + f)
        m, ep = train_one(fit_i, es_i, s * 10 + f)
        oof[vai] = predict(m, torch.tensor(vai, device=dev)); tst += predict(m, test_t) / a.folds
        print(f'seed {s} fold {f} epoch {ep} ll {log_loss(y[vai], oof[vai]):.5f} ({time.time() - t0:.0f}s)', flush=True)
    per_seed.append({'seed': s, 'logloss': log_loss(y, oof), 'auc': roc_auc_score(y, oof)}); oofs.append(oof); tests.append(tst)
    print(per_seed[-1], flush=True)
    # save the running average after every seed so an interrupted run keeps its finished seeds
    np.save(ROOT / f'oof_v50/oof_{a.tag}.npy', np.mean(oofs, 0)); np.save(ROOT / f'oof_v50/test_{a.tag}.npy', np.mean(tests, 0))
o = np.mean(oofs, 0); ll, auc = log_loss(y, o), roc_auc_score(y, o); score = 0.6 * (1 - ll / 0.595) + 0.4 * auc
print(f'AVG: LL {ll:.5f} AUC {auc:.5f} score {score:.5f}', flush=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = ROOT / 'runs' / f'v50_{a.tag}_{time.strftime("%Y%m%d_%H%M%S")}'; d.mkdir(parents=True)
(d / 'record.json').write_text(json.dumps({'args': vars(a), 'per_seed': per_seed, 'logloss': ll, 'auc': auc, 'score': score, 'seconds': time.time() - t0,
    'torch': torch.__version__, 'script_sha256': sha(__file__), 'data_sha256': {f: sha(ROOT / 'data/raw' / f) for f in ('Train.csv', 'Test.csv')},
    'outputs_sha256': {f: sha(ROOT / 'oof_v50' / f'{f}_{a.tag}.npy') for f in ('oof', 'test')}}, indent=1))
