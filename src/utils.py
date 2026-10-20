import os
import random
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss


def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)


def evaluate_metrics(y_true, y_pred, eps: float = 1e-15):
    """
    Evaluates both challenge metrics:
    - Log Loss (60% weight on Zindi leaderboard)
    - ROC-AUC (40% weight on Zindi leaderboard)
    """
    p_clipped = np.clip(y_pred, eps, 1.0 - eps)
    loss = float(log_loss(y_true, p_clipped))
    auc = float(roc_auc_score(y_true, p_clipped))
    return loss, auc


def save_submission(test_ids, preds, output_path: str, target_col: str = "Target", clip_eps: float = 1e-15):
    """
    Saves predictions adhering to Zindi submission format:
    - Column headers: 'ID', 'Target'
    - Strictly raw unrounded predicted probabilities
    - Clipped to avoid numerical edge-case log-loss explosion
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    preds_clipped = np.clip(preds, clip_eps, 1.0 - clip_eps)
    
    sub = pd.DataFrame({
        "ID": test_ids,
        target_col: preds_clipped
    })
    
    # Assertions for safety
    assert len(sub) == len(test_ids), f"Submission row mismatch: expected {len(test_ids)}, got {len(sub)}"
    assert not sub[target_col].isnull().any(), "Submission contains NaN values!"
    assert sub[target_col].min() >= 0.0 and sub[target_col].max() <= 1.0, "Probabilities outside [0, 1]!"
    
    sub.to_csv(output_path, index=False)
    print(f"Submission saved: {output_path}")
    print(f"  Shape: {sub.shape}")
    print(f"  Stats - Min: {sub[target_col].min():.5f}, Mean: {sub[target_col].mean():.5f}, Max: {sub[target_col].max():.5f}")
    return sub
