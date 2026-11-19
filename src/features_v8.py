"""Feature set v8: Feature set v7 + Empirical Bayes Out-Of-Fold Target Encoding on Demographic Interactions.
Features: 544 total features.
Key additions:
- Empirical Bayes Target Encoded default rates on demographic cells:
  - segment_x_earning_pattern
  - region_x_segment
  - smartphone_x_segment
  - region_x_earning_pattern
  - gender_x_earning_pattern
- Strictly computed out-of-fold during training and mapped to test with prior smoothing m=25.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.features_v7 import create_features_v7

INTERACTIONS = {
    "te_seg_earn": ("segment", "earning_pattern"),
    "te_reg_seg": ("region", "segment"),
    "te_reg_earn": ("region", "earning_pattern"),
    "te_phone_seg": ("smartphone", "segment"),
    "te_gender_earn": ("gender", "earning_pattern")
}


def add_interaction_keys(df: pd.DataFrame) -> dict:
    """Builds categorical cross keys for target encoding."""
    keys = {}
    for col_name, (c1, c2) in INTERACTIONS.items():
        keys[col_name] = df[c1].astype(str) + "_" + df[c2].astype(str)
    return keys


def compute_target_encodings(train_df: pd.DataFrame, test_df: pd.DataFrame, y_train: np.ndarray, trn_idx: np.ndarray, val_idx: np.ndarray, smoothing: float = 25.0):
    """
    Computes strictly out-of-fold target encodings for validation,
    and returns mappings fitted on the training fold for validation and test.
    """
    global_mean = float(y_train[trn_idx].mean())
    train_keys = add_interaction_keys(train_df)
    test_keys = add_interaction_keys(test_df)
    
    val_encoded = {}
    test_encoded = {}
    
    for col_name in INTERACTIONS:
        s_tr = train_keys[col_name].iloc[trn_idx]
        y_tr = y_train[trn_idx]
        
        counts = s_tr.groupby(s_tr).count()
        sums = pd.Series(y_tr, index=s_tr.index).groupby(s_tr).sum()
        enc_map = (sums + smoothing * global_mean) / (counts + smoothing)
        
        val_encoded[col_name] = train_keys[col_name].iloc[val_idx].map(enc_map).fillna(global_mean).values
        test_encoded[col_name] = test_keys[col_name].map(enc_map).fillna(global_mean).values
        
    return val_encoded, test_encoded
