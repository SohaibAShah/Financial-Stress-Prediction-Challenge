"""Feature set v10: Feature set v9 + Cash Flow Volatility + Safety Net Reliance + Survival Runway.
Features: 575 total features.
Key additions:
- deposit_volatility_coef (CV of monthly deposits across 6 months, corr: +0.068)
- withdraw_volatility_coef (CV of monthly withdrawals across 6 months, corr: +0.045)
- p2p_dependency_ratio (P2P financial aid received / total income)
- p2p_support_collapse (recent P2P received vs prior P2P received)
- tx_per_active_day_90d (transaction frequency per active day)
- value_per_active_day_90d (turnover velocity per active day)
- living_exp_runway_months (survival runway under zero income based on committed grocery/utility bills)
"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.features_v9 import create_features_v9


def create_features_v10(df: pd.DataFrame, ref_df: pd.DataFrame = None) -> pd.DataFrame:
    """Computes Feature Set v10 combining v9 with Volatility and Survival Runway metrics."""
    base_df = create_features_v9(df, ref_df=ref_df)
    
    f = lambda c: df[c].values.astype(float) if c in df.columns else np.zeros(len(df))
    v10_feats = {}
    
    # -------------------------------------------------------------
    # 1. Monthly Volatility Coefficients (CV = std / mean)
    # -------------------------------------------------------------
    dep_matrix = np.column_stack([f(f"m{m}_deposit_total_value") for m in range(1, 7)])
    dep_mean = dep_matrix.mean(axis=1)
    dep_std = dep_matrix.std(axis=1)
    v10_feats["deposit_volatility_coef"] = dep_std / (dep_mean + 10.0)
    
    wdr_matrix = np.column_stack([f(f"m{m}_withdraw_total_value") for m in range(1, 7)])
    wdr_mean = wdr_matrix.mean(axis=1)
    wdr_std = wdr_matrix.std(axis=1)
    v10_feats["withdraw_volatility_coef"] = wdr_std / (wdr_mean + 10.0)
    
    bal_matrix = np.column_stack([f(f"m{m}_daily_avg_bal") for m in range(1, 7)])
    bal_mean = bal_matrix.mean(axis=1)
    bal_std = bal_matrix.std(axis=1)
    v10_feats["bal_volatility_coef"] = bal_std / (bal_mean + 10.0)
    
    # -------------------------------------------------------------
    # 2. P2P Reliance & Safety Net Collapse
    # -------------------------------------------------------------
    recv_recent = sum(f(f"m{m}_received_total_value") for m in [1, 2, 3])
    recv_prior = sum(f(f"m{m}_received_total_value") for m in [4, 5, 6])
    dep_recent = sum(f(f"m{m}_deposit_total_value") for m in [1, 2, 3])
    
    v10_feats["p2p_dependency_ratio"] = recv_recent / (recv_recent + dep_recent + 10.0)
    v10_feats["p2p_support_collapse"] = (recv_recent + 1.0) / (recv_prior + 10.0)
    
    # -------------------------------------------------------------
    # 3. Activity Decoupling (Intensity per active day)
    # -------------------------------------------------------------
    tot_vol_recent = sum(
        f(f"m{m}_deposit_volume") + f(f"m{m}_withdraw_volume") +
        f(f"m{m}_paybill_volume") + f(f"m{m}_merchantpay_volume")
        for m in [1, 2, 3]
    )
    tot_val_recent = sum(
        f(f"m{m}_deposit_total_value") + f(f"m{m}_withdraw_total_value") +
        f(f"m{m}_paybill_total_value") + f(f"m{m}_merchantpay_total_value")
        for m in [1, 2, 3]
    )
    active_days = f("x_90_d_activity_rate") * 90.0 + 1.0
    v10_feats["tx_per_active_day_90d"] = tot_vol_recent / active_days
    v10_feats["value_per_active_day_90d"] = tot_val_recent / active_days
    
    # -------------------------------------------------------------
    # 4. Committed Living Expense Survival Runway
    # -------------------------------------------------------------
    exp_m1 = f("m1_merchantpay_total_value") + f("m1_paybill_total_value")
    exp_3m = sum(f(f"m{m}_merchantpay_total_value") + f(f"m{m}_paybill_total_value") for m in [1, 2, 3]) / 3.0
    v10_feats["living_exp_runway_months"] = (f("m1_daily_avg_bal") + 1.0) / (exp_m1 + 10.0)
    v10_feats["living_exp_runway_recent3"] = (f("m1_daily_avg_bal") + 1.0) / (exp_3m + 10.0)
    
    # Filter out duplicate columns
    v10_feats = {k: v for k, v in v10_feats.items() if k not in base_df.columns}
    
    add_df = pd.DataFrame(v10_feats, index=df.index)
    full_v10 = pd.concat([base_df, add_df], axis=1)
    return full_v10
