"""Feature set v11: Feature set v10 + Formal Banking Liquidity Buffers + Counterparty Concentration.
Key additions:
- has_bank_recent: Active bank transfers in M1-M3 (corr: -0.0742)
- bank_stopped: Bank transfers present in M4-M6 but completely severed to 0 in M1-M3 (corr: +0.0433)
- bank_banks_recent: Total active distinct institutional banking counterparties in M1-M3 (corr: -0.0579)
- bank_vol_diff: Drop in bank transfer frequency between prior and recent 90-day periods (corr: -0.0478)
- bank_diff_rec_old: Net dollar inflow shift from formal banking channel (corr: -0.0269)
- bank_share_recent: Share of total cash inflow derived from formal banking
- deposit_conc_recent3: Largest single deposit relative to total deposits in M1-M3 (corr: +0.0483)
- received_conc_recent3: Largest single P2P received relative to total P2P in M1-M3 (corr: +0.0418)
- withdraw_conc_recent3: Concentration of largest cash withdrawal in M1-M3 (corr: -0.0318)
- Monthly channel concentrations (m1_deposit_conc, m1_withdraw_conc, m1_paybill_conc, m1_received_conc)
- Second-order temporal curvature (bal_curvature_m1_m2_m3, dep_curvature, wdr_curvature)
"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.features_v10 import create_features_v10


def create_features_v11(df: pd.DataFrame, ref_df: pd.DataFrame = None) -> pd.DataFrame:
    """Computes Feature Set v11 combining v10 with Banking Buffers and Counterparty Concentration."""
    base_df = create_features_v10(df, ref_df=ref_df)
    
    f = lambda c: df[c].values.astype(float) if c in df.columns else np.zeros(len(df))
    v11_feats = {}
    
    # -------------------------------------------------------------
    # 1. Formal Banking Liquidity Buffer & Channel Severance
    # -------------------------------------------------------------
    b_rec = sum(f(f"m{m}_transfer_from_bank_total_value") for m in [1, 2, 3])
    b_old = sum(f(f"m{m}_transfer_from_bank_total_value") for m in [4, 5, 6])
    b_vol_rec = sum(f(f"m{m}_transfer_from_bank_volume") for m in [1, 2, 3])
    b_vol_old = sum(f(f"m{m}_transfer_from_bank_volume") for m in [4, 5, 6])
    b_banks_rec = sum(f(f"m{m}_transfer_from_bank_banks") for m in [1, 2, 3])
    b_banks_old = sum(f(f"m{m}_transfer_from_bank_banks") for m in [4, 5, 6])
    
    inflow_rec = sum(f(f"m{m}_deposit_total_value") + f(f"m{m}_received_total_value") + f(f"m{m}_transfer_from_bank_total_value") for m in [1, 2, 3])
    
    v11_feats["has_bank_recent"] = (b_rec > 0).astype(float)
    v11_feats["has_bank_old"] = (b_old > 0).astype(float)
    v11_feats["bank_stopped"] = ((b_old > 0) & (b_rec == 0)).astype(float)
    v11_feats["bank_started"] = ((b_old == 0) & (b_rec > 0)).astype(float)
    v11_feats["bank_banks_recent"] = b_banks_rec
    v11_feats["bank_banks_diff"] = b_banks_rec - b_banks_old
    v11_feats["bank_vol_recent"] = b_vol_rec
    v11_feats["bank_vol_diff"] = b_vol_rec - b_vol_old
    v11_feats["bank_diff_rec_old"] = b_rec - b_old
    v11_feats["bank_ratio_rec_old"] = (b_rec + 1.0) / (b_old + 10.0)
    v11_feats["bank_share_recent"] = b_rec / (inflow_rec + 10.0)
    
    # -------------------------------------------------------------
    # 2. Counterparty Concentration & Lump-Sum Distress Ratios
    # -------------------------------------------------------------
    for ch in ["deposit", "withdraw", "received", "paybill", "merchantpay", "mm_send"]:
        # Recent 3 months concentration
        hi_3 = sum(f(f"m{m}_{ch}_highest_amount") for m in [1, 2, 3])
        tot_3 = sum(f(f"m{m}_{ch}_total_value") for m in [1, 2, 3])
        v11_feats[f"{ch}_conc_recent3"] = np.where(tot_3 > 0, hi_3 / (tot_3 + 1.0), 0.0)
        
        # M1 immediate concentration
        hi_1 = f(f"m1_{ch}_highest_amount")
        tot_1 = f(f"m1_{ch}_total_value")
        v11_feats[f"{ch}_conc_m1"] = np.where(tot_1 > 0, hi_1 / (tot_1 + 1.0), 0.0)
        
    # -------------------------------------------------------------
    # 3. Second-Order Temporal Curvature (Acceleration of Deterioration)
    # -------------------------------------------------------------
    v11_feats["bal_curvature_m1_m2_m3"] = f("m1_daily_avg_bal") - 2 * f("m2_daily_avg_bal") + f("m3_daily_avg_bal")
    v11_feats["dep_curvature_m1_m2_m3"] = f("m1_deposit_total_value") - 2 * f("m2_deposit_total_value") + f("m3_deposit_total_value")
    v11_feats["wdr_curvature_m1_m2_m3"] = f("m1_withdraw_total_value") - 2 * f("m2_withdraw_total_value") + f("m3_withdraw_total_value")
    v11_feats["net_cash_curvature"] = (
        (f("m1_deposit_total_value") - f("m1_withdraw_total_value")) -
        2 * (f("m2_deposit_total_value") - f("m2_withdraw_total_value")) +
        (f("m3_deposit_total_value") - f("m3_withdraw_total_value"))
    )
    
    # Filter duplicate columns
    v11_feats = {k: v for k, v in v11_feats.items() if k not in base_df.columns}
    
    add_df = pd.DataFrame(v11_feats, index=df.index)
    full_v11 = pd.concat([base_df, add_df], axis=1)
    return full_v11
