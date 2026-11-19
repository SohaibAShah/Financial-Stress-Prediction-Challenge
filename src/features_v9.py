"""Feature set v9: Feature set v7 + Living Expense Burden + Social Safety Net Depletion Ratios.
Features: 555 total features.
Key additions:
- living_exp_to_bal_m1..m6 (Merchant Pay + Paybill living expenses relative to daily balance)
- living_exp_recent_vs_prior_ratio (Recent committed living expenses vs prior 90-day expenses, corr: +0.087)
- recent_exp_to_recent_bal_ratio (Recent committed expenses vs recent average balance, corr: +0.087)
- p2p_net_outflow_recent (Mobile money send vs received net burn, corr: +0.036)
- p2p_send_over_recv_recent (Mobile money send vs received ratio)
"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.features_v7 import create_features_v7


def create_features_v9(df: pd.DataFrame, ref_df: pd.DataFrame = None) -> pd.DataFrame:
    """Computes Feature Set v9 combining v7 with Living Expense Burdens and Safety Net Depletion."""
    base_df = create_features_v7(df, ref_df=ref_df)
    
    f = lambda c: df[c].values.astype(float) if c in df.columns else np.zeros(len(df))
    v9_feats = {}
    
    # 1. Monthly Living Expenses (Merchant Pay + Utility Bill Pay)
    for m in range(1, 7):
        exp = f(f"m{m}_merchantpay_total_value") + f(f"m{m}_paybill_total_value")
        bal = f(f"m{m}_daily_avg_bal")
        dep = f(f"m{m}_deposit_total_value")
        v9_feats[f"living_exp_to_bal_m{m}"] = exp / (bal + 10.0)
        v9_feats[f"living_exp_to_dep_m{m}"] = exp / (dep + 10.0)
        v9_feats[f"living_exp_m{m}"] = exp
        
    recent_exp = v9_feats["living_exp_m1"] + v9_feats["living_exp_m2"] + v9_feats["living_exp_m3"]
    prior_exp = v9_feats["living_exp_m4"] + v9_feats["living_exp_m5"] + v9_feats["living_exp_m6"]
    
    v9_feats["living_exp_recent_vs_prior_ratio"] = (recent_exp + 1.0) / (prior_exp + 10.0)
    v9_feats["living_exp_recent_vs_prior_diff"] = recent_exp - prior_exp
    
    recent_bal = (f("m1_daily_avg_bal") + f("m2_daily_avg_bal") + f("m3_daily_avg_bal")) / 3.0
    v9_feats["recent_exp_to_recent_bal_ratio"] = (recent_exp / 3.0) / (recent_bal + 10.0)
    
    # 2. P2P Safety Net Depletion (Sending money out vs Receiving financial support)
    p2p_sent_recent = sum(f(f"m{m}_mm_send_total_value") for m in [1, 2, 3])
    p2p_recv_recent = sum(f(f"m{m}_received_total_value") for m in [1, 2, 3])
    v9_feats["p2p_net_outflow_recent"] = p2p_sent_recent - p2p_recv_recent
    v9_feats["p2p_send_over_recv_recent"] = (p2p_sent_recent + 1.0) / (p2p_recv_recent + 10.0)
    
    # 3. Ratio of Living Expenses to Total Cash Inflow
    recent_inflow = sum(f(f"m{m}_deposit_total_value") + f(f"m{m}_received_total_value") for m in [1, 2, 3])
    v9_feats["recent_exp_to_total_inflow_ratio"] = recent_exp / (recent_inflow + 10.0)
    
    # Filter out duplicate columns
    v9_feats = {k: v for k, v in v9_feats.items() if k not in base_df.columns}
    
    add_df = pd.DataFrame(v9_feats, index=df.index)
    full_v9 = pd.concat([base_df, add_df], axis=1)
    return full_v9
