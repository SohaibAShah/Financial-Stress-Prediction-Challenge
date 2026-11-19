"""Feature set v6: Feature set v5 + Regime Change & Quarter-over-Quarter Liquidity Cliff Features.
Captures the transition between the prior 90-day block (m4..m6) and recent 90-day block (m1..m3):
- Recent vs Prior Balance collapse and ratios (correlation up to -0.214)
- Recent vs Prior Net Cash Flow implosion & consecutive deficit months
- Channel-specific shifts (withdrawal surges vs deposit freezes)
- Cash burn rate and runway in months
- Agent relationship decay ratios
"""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

from src.features_v5 import create_features_v5


def create_features_v6(df: pd.DataFrame, ref_df: pd.DataFrame = None) -> pd.DataFrame:
    """Computes Feature Set v6 combining v5 with Regime Change Liquidity Cliff metrics."""
    base_df = create_features_v5(df, ref_df=ref_df)
    
    new_feats = {}
    f = lambda c: df[c].values.astype(float) if c in df.columns else np.zeros(len(df))
    
    # -------------------------------------------------------------
    # 1. 3-Month Block Balance Regime (m1..m3 vs m4..m6)
    # -------------------------------------------------------------
    recent_bal = (f("m1_daily_avg_bal") + f("m2_daily_avg_bal") + f("m3_daily_avg_bal")) / 3.0
    prior_bal = (f("m4_daily_avg_bal") + f("m5_daily_avg_bal") + f("m6_daily_avg_bal")) / 3.0
    
    new_feats["bal_recent_vs_prior_diff"] = recent_bal - prior_bal
    new_feats["bal_recent_vs_prior_ratio"] = (recent_bal + 1.0) / (prior_bal + 10.0)
    new_feats["bal_pct_collapse"] = (recent_bal - prior_bal) / (prior_bal + 10.0)
    new_feats["bal_m1_over_m6"] = (f("m1_daily_avg_bal") + 1.0) / (f("m6_daily_avg_bal") + 10.0)
    new_feats["bal_m1_over_prior3"] = (f("m1_daily_avg_bal") + 1.0) / (prior_bal + 10.0)
    new_feats["bal_m1_minus_m2"] = f("m1_daily_avg_bal") - f("m2_daily_avg_bal")
    new_feats["bal_m2_minus_m3"] = f("m2_daily_avg_bal") - f("m3_daily_avg_bal")
    new_feats["bal_m3_minus_m4"] = f("m3_daily_avg_bal") - f("m4_daily_avg_bal")
    
    # -------------------------------------------------------------
    # 2. 3-Month Block Net Cash Flow & Deficit Counts
    # -------------------------------------------------------------
    net_flows = [f(f"m{m}_deposit_total_value") - f(f"m{m}_withdraw_total_value") for m in range(1, 7)]
    recent_flow = net_flows[0] + net_flows[1] + net_flows[2]
    prior_flow = net_flows[3] + net_flows[4] + net_flows[5]
    
    new_feats["flow_recent_vs_prior_diff"] = recent_flow - prior_flow
    new_feats["flow_recent_3m_sum"] = recent_flow
    new_feats["flow_prior_3m_sum"] = prior_flow
    new_feats["flow_flip_to_negative"] = ((prior_flow > 0) & (recent_flow < 0)).astype(float)
    new_feats["consecutive_negative_flow_3m"] = (
        (net_flows[0] < 0).astype(float) + (net_flows[1] < 0).astype(float) + (net_flows[2] < 0).astype(float)
    )
    new_feats["consecutive_negative_flow_6m"] = sum((nf < 0).astype(float) for nf in net_flows)
    
    # -------------------------------------------------------------
    # 3. Channel Shifts: Recent vs Prior for Major Channel Families
    # -------------------------------------------------------------
    channel_prefixes = [
        "deposit_total_value", "withdraw_total_value",
        "deposit_volume", "withdraw_volume",
        "deposit_agents", "withdraw_agents",
        "mm_send_total_value", "received_total_value",
        "paybill_total_value", "transfer_from_bank_total_value"
    ]
    
    for prefix in channel_prefixes:
        if f"m1_{prefix}" in df.columns:
            r_sum = sum(f(f"m{m}_{prefix}") for m in [1, 2, 3])
            p_sum = sum(f(f"m{m}_{prefix}") for m in [4, 5, 6])
            new_feats[f"{prefix}_recent_vs_prior_diff"] = r_sum - p_sum
            new_feats[f"{prefix}_recent_vs_prior_ratio"] = (r_sum + 0.1) / (p_sum + 0.1)
            
    # -------------------------------------------------------------
    # 4. Outflow-to-Inflow Imbalance Shifts
    # -------------------------------------------------------------
    recent_in = sum(f(f"m{m}_deposit_total_value") + f(f"m{m}_received_total_value") for m in [1, 2, 3])
    recent_out = sum(f(f"m{m}_withdraw_total_value") + f(f"m{m}_mm_send_total_value") for m in [1, 2, 3])
    prior_in = sum(f(f"m{m}_deposit_total_value") + f(f"m{m}_received_total_value") for m in [4, 5, 6])
    prior_out = sum(f(f"m{m}_withdraw_total_value") + f(f"m{m}_mm_send_total_value") for m in [4, 5, 6])
    
    new_feats["out_in_ratio_recent3"] = (recent_out + 1.0) / (recent_in + 1.0)
    new_feats["out_in_ratio_prior3"] = (prior_out + 1.0) / (prior_in + 1.0)
    new_feats["out_in_ratio_acceleration"] = new_feats["out_in_ratio_recent3"] / (new_feats["out_in_ratio_prior3"] + 0.01)
    
    # -------------------------------------------------------------
    # 5. Burn Rate & Cash Runway
    # -------------------------------------------------------------
    net_burn_m1 = np.maximum(0, f("m1_withdraw_total_value") - f("m1_deposit_total_value"))
    net_burn_recent3 = np.maximum(0, recent_out - recent_in) / 3.0
    new_feats["cash_burn_runway_m1_months"] = (f("m1_daily_avg_bal") + 1.0) / (net_burn_m1 + 10.0)
    new_feats["cash_burn_runway_recent3_months"] = (f("m1_daily_avg_bal") + 1.0) / (net_burn_recent3 + 10.0)
    new_feats["is_burning_cash_rapidly"] = ((recent_flow < 0) & (f("m1_daily_avg_bal") < recent_bal)).astype(float)
    new_feats["critically_low_runway_flag"] = (new_feats["cash_burn_runway_recent3_months"] < 1.0).astype(float)
    
    # Combine with base_df
    add_df = pd.DataFrame(new_feats, index=df.index)
    full_v6 = pd.concat([base_df, add_df], axis=1)
    return full_v6
