import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

data = np.load(ROOT / 'data/processed/top250_data.npz')
print("Keys in top250_data.npz:", data.files)
print("X_tr_num shape:", data['X_tr_num'].shape)
print("X_te_num shape:", data['X_te_num'].shape)

# Let's check if there are feature names saved anywhere
for f in Path(ROOT / 'data/processed').glob('*'):
    print(f.name)
