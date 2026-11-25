import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/v49'))
from block_features import block_features
T = 'liquidity_stress_next_30d'; CATS = ['gender', 'region', 'smartphone', 'segment', 'earning_pattern']

def load():
    tr = pd.read_csv(ROOT / 'data/raw/Train.csv'); te = pd.read_csv(ROOT / 'data/raw/Test.csv')
    d = np.load(ROOT / 'data/processed/top250_data.npz', allow_pickle=False)
    A = pd.DataFrame(d['X_tr_num']).add_prefix('t_'); At = pd.DataFrame(d['X_te_num']).add_prefix('t_')
    B = block_features(tr).add_prefix('b_'); Bt = block_features(te).add_prefix('b_')
    X = pd.concat([A, B], axis=1).replace([np.inf, -np.inf], np.nan); Xt = pd.concat([At, Bt], axis=1).replace([np.inf, -np.inf], np.nan)
    return X, Xt, tr[CATS].astype(str), te[CATS].astype(str), tr[T].values, te['ID'].values
