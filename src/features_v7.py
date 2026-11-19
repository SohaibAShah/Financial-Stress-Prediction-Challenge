"""Feature set v7: Feature set v6 + Peak-to-Trough Liquidity Destruction + Urgent Month-over-Month Acceleration + Categorical Demographic Crosses.
Features: 534 total features.
Key additions:
- bal_peak_to_recent_min_ratio (correlation -0.160)
- consecutive_bal_drop_steps (correlation +0.100)
- bal_peak_to_recent_min_drop (correlation +0.085)
- m1_emergency_drain_ratio (highest withdraw single transaction vs daily avg bal)
- arpu_to_bal_m1_v7 (telecom bill pressure relative to liquidity)
- Demographic joint cells: segment_x_earning_pattern, region_x_segment
"""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

from src.features_v6 import create_features_v6


def create_features_v7(df: pd.DataFrame, ref_df: pd.DataFrame = None) -> pd.DataFrame:
    """Computes Feature Set v7 combining v6 with Peak-to-Trough Liquidity Drops and Cross-Demographics."""
    base_df = create_features_v6(df, ref_df=ref_df)
    
    new_feats = {}
    f = lambda c: df[c].values.astype(float) if c in df.columns else np.zeros(len(df))
    
    # 1. Peak to Trough Liquidity Collapse
    max_bal = np.maximum.reduce([f(f"m{m}_daily_avg_bal") for m in range(1, 7)])
    min_recent_bal = np.minimum.reduce([f(f"m{m}_daily_avg_bal") for m in range(1, 4)])
    new_feats["bal_peak_to_recent_min_drop"] = max_bal - min_recent_bal
    new_feats["bal_peak_to_recent_min_ratio"] = (min_recent_bal + 1.0) / (max_bal + 10.0)
    new_feats["bal_peak_to_m1_drop"] = max_bal - f("m1_daily_avg_bal")
    new_feats["bal_peak_to_m1_ratio"] = (f("m1_daily_avg_bal") + 1.0) / (max_bal + 10.0)
    
    # 2. Urgent Month-over-Month Acceleration
    new_feats["wdr_val_m1_vs_m2_ratio"] = (f("m1_withdraw_total_value") + 1.0) / (f("m2_withdraw_total_value") + 10.0)
    new_feats["dep_val_m1_vs_m2_ratio"] = (f("m1_deposit_total_value") + 1.0) / (f("m2_deposit_total_value") + 10.0)
    new_feats["wdr_vol_m1_vs_m2_ratio"] = (f("m1_withdraw_volume") + 0.1) / (f("m2_withdraw_volume") + 0.1)
    new_feats["dep_vol_m1_vs_m2_ratio"] = (f("m1_deposit_volume") + 0.1) / (f("m2_deposit_volume") + 0.1)
    
    # 3. Emergency Single Drain / Lumpiness
    new_feats["m1_emergency_drain_ratio"] = f("m1_withdraw_highest_amount") / (f("m1_daily_avg_bal") + 10.0)
    new_feats["m2_emergency_drain_ratio"] = f("m2_withdraw_highest_amount") / (f("m2_daily_avg_bal") + 10.0)
    new_feats["m1_wdr_lumpiness"] = f("m1_withdraw_highest_amount") / (f("m1_withdraw_total_value") + 10.0)
    new_feats["m1_dep_lumpiness"] = f("m1_deposit_highest_amount") / (f("m1_deposit_total_value") + 10.0)
    
    # 4. Fixed Burden / Bill Pressure relative to Balance
    new_feats["arpu_to_bal_m1_v7"] = f("arpu") / (f("m1_daily_avg_bal") + 10.0)
    new_feats["paybill_to_bal_m1_v7"] = f("m1_paybill_total_value") / (f("m1_daily_avg_bal") + 10.0)
    
    # 5. Consecutive Drawdown Steps (Did balance step down from m4->m3, m3->m2, m2->m1?)
    drop_43 = (f("m3_daily_avg_bal") < f("m4_daily_avg_bal"))
    drop_32 = (f("m2_daily_avg_bal") < f("m3_daily_avg_bal"))
    drop_21 = (f("m1_daily_avg_bal") < f("m2_daily_avg_bal"))
    new_feats["consecutive_bal_drop_steps"] = drop_43.astype(float) + drop_32.astype(float) + drop_21.astype(float)
    new_feats["triple_drop_flag"] = (drop_43 & drop_32 & drop_21).astype(float)
    
    # 6. Categorical Crosses
    new_feats["seg_x_earn"] = df["segment"].astype(str) + "_" + df["earning_pattern"].astype(str)
    new_feats["reg_x_seg"] = df["region"].astype(str) + "_" + df["segment"].astype(str)
    
    # Filter out any duplicate column name that already exists in base_df
    new_feats = {k: v for k, v in new_feats.items() if k not in base_df.columns}
    
    add_df = pd.DataFrame(new_feats, index=df.index)
    full_v7 = pd.concat([base_df, add_df], axis=1)
    return full_v7
