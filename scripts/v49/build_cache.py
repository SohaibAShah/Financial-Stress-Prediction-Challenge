"""Rebuild data/processed/top250_data.npz: feature set v11 (peer medians from train+test features, no labels), columns from src/top250_features.json."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.features_v11 import create_features_v11
tr = pd.read_csv(ROOT / 'data/raw/Train.csv'); te = pd.read_csv(ROOT / 'data/raw/Test.csv')
ref = pd.concat([tr.drop(columns='liquidity_stress_next_30d'), te], ignore_index=True)
ftr, fte = create_features_v11(tr, ref_df=ref), create_features_v11(te, ref_df=ref)
names = json.loads((ROOT / 'src/top250_features.json').read_text())
num = [c for c in names if pd.api.types.is_numeric_dtype(ftr[c])]
print(len(names), 'listed;', len(num), 'numeric; non-numeric:', [c for c in names if c not in num])
np.savez(ROOT / 'data/processed/top250_data.npz', X_tr_num=ftr[num].values.astype(np.float64), X_te_num=fte[num].values.astype(np.float64), names=np.array(num))
