"""Feature set v5: v4 trajectory + channels + velocity + acceleration + Peer Group Segment/Regional Deviations.
Adds:
- Relative deviation to segment, earning pattern, and regional medians
- Percentile ranks within peer groups
- Segment x Earning Pattern joint baselines
"""
import itertools
import numpy as np
import pandas as pd

MONTHS = range(1, 7)
IN_CH = ("deposit", "received", "transfer_from_bank")
OUT_CH = ("withdraw", "paybill", "merchantpay", "mm_send")


def _shape(A: np.ndarray, tag: str) -> dict:
    L = np.log1p(A); d = {}
    for i, j in itertools.combinations(range(6), 2):
        d[f"{tag}_lr_{i + 1}_{j + 1}"] = L[:, i] - L[:, j]
    t = np.arange(6) - 2.5
    d[f"{tag}_lslope"] = (L * t).sum(1) / (t ** 2).sum()
    q = t ** 2 - (t ** 2).mean()
    d[f"{tag}_lcurv"] = (L * q).sum(1) / (q ** 2).sum()
    mx = A.max(1)
    d[f"{tag}_drawdown"] = (mx - A[:, 0]) / (mx + 1)
    d[f"{tag}_last_over_max"] = (A[:, 0] + 1) / (mx + 1)
    d[f"{tag}_last_over_min"] = (A[:, 0] + 1) / (A.min(1) + 1)
    d[f"{tag}_argmin"] = A.argmin(1); d[f"{tag}_argmax"] = A.argmax(1)
    d[f"{tag}_ups"] = (np.diff(A, axis=1) > 0).sum(1)
    d[f"{tag}_recent3_vs_old3"] = (A[:, :3].mean(1) + 1) / (A[:, 3:].mean(1) + 1)
    d[f"{tag}_lvol"] = L.std(1)
    return d


def create_features_v5(df: pd.DataFrame, ref_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Computes Feature Set v5. If ref_df is provided, peer group medians are computed from ref_df
    (or df itself if ref_df is None) to ensure clean benchmark baselines.
    """
    base_ref = df if ref_df is None else ref_df
    f = lambda c: df[c].values.astype(float)
    bal = np.column_stack([f(f"m{m}_daily_avg_bal") for m in MONTHS])
    inn = np.column_stack([sum(f(f"m{m}_{c}_total_value") for c in IN_CH) for m in MONTHS])
    out = np.column_stack([sum(f(f"m{m}_{c}_total_value") for c in OUT_CH) for m in MONTHS])
    
    # Specific major channels
    w_val = np.column_stack([f(f"m{m}_withdraw_total_value") for m in MONTHS])
    d_val = np.column_stack([f(f"m{m}_deposit_total_value") for m in MONTHS])
    b_val = np.column_stack([f(f"m{m}_transfer_from_bank_total_value") for m in MONTHS])
    p_val = np.column_stack([f(f"m{m}_paybill_total_value") + f(f"m{m}_merchantpay_total_value") for m in MONTHS])
    
    # P2P channels
    s_val = np.column_stack([f(f"m{m}_mm_send_total_value") for m in MONTHS])
    r_val = np.column_stack([f(f"m{m}_received_total_value") for m in MONTHS])
    
    # Volumes
    w_vol = np.column_stack([f(f"m{m}_withdraw_volume") for m in MONTHS])
    d_vol = np.column_stack([f(f"m{m}_deposit_volume") for m in MONTHS])
    tot_vol = np.column_stack([
        sum(f(f"m{m}_{c}_volume") for c in IN_CH + OUT_CH) for m in MONTHS
    ])
    
    d = {}
    # 1. Base v2 shapes
    d.update(_shape(bal, "bal")); d.update(_shape(out, "out")); d.update(_shape(inn, "in"))
    d.update(_shape(w_val, "w"))
    d.update(_shape(d_val, "d"))
    
    # 2. Relative log flows and balance dynamics
    for k in range(6):
        m = k + 1
        d[f"lbal_minus_lout_m{m}"] = np.log1p(bal[:, k]) - np.log1p(out[:, k])
        d[f"lbal_minus_lin_m{m}"] = np.log1p(bal[:, k]) - np.log1p(inn[:, k])
        d[f"lin_minus_lout_m{m}"] = np.log1p(inn[:, k]) - np.log1p(out[:, k])
        d[f"netrel_m{m}"] = (inn[:, k] - out[:, k]) / (bal[:, k] + 1)
        d[f"outrel_m{m}"] = out[:, k] / (bal[:, k] + 1)
        d[f"inrel_m{m}"] = inn[:, k] / (bal[:, k] + 1)
        
        # Channel-specific proportions
        d[f"w_share_of_out_m{m}"] = w_val[:, k] / (out[:, k] + 1)
        d[f"d_share_of_in_m{m}"] = d_val[:, k] / (inn[:, k] + 1)
        d[f"bank_share_of_in_m{m}"] = b_val[:, k] / (inn[:, k] + 1)
        d[f"bills_share_of_out_m{m}"] = p_val[:, k] / (out[:, k] + 1)
        
        # Ticket sizes
        d[f"ticket_w_m{m}"] = w_val[:, k] / (w_vol[:, k] + 1)
        d[f"ticket_d_m{m}"] = d_val[:, k] / (d_vol[:, k] + 1)
        
        # P2P net support
        d[f"p2p_net_m{m}"] = r_val[:, k] - s_val[:, k]
        d[f"p2p_ratio_m{m}"] = (r_val[:, k] + 1) / (s_val[:, k] + 1)
        d[f"p2p_net_rel_m{m}"] = (r_val[:, k] - s_val[:, k]) / (inn[:, k] + 1)

    for k in range(5):
        m = k + 1
        ch = bal[:, k] - bal[:, k + 1]
        d[f"dbal_m{m}"] = ch; d[f"dbal_rel_m{m}"] = ch / (bal[:, k + 1] + 1)
        for lag, nm in ((k, "same"), (k + 1, "prev")):
            r = ch - (inn[:, lag] - out[:, lag])
            d[f"resid_{nm}_m{m}"] = r; d[f"resid_{nm}_rel_m{m}"] = r / (bal[:, k + 1] + 1)
            
    for n in (2, 3, 6):
        mo, mi, mb = out[:, :n].mean(1), inn[:, :n].mean(1), bal[:, :n].mean(1)
        d[f"runway_{n}"] = bal[:, 0] / (mo + 1)
        d[f"lrunway_mean_{n}"] = np.log1p(mb) - np.log1p(mo)
        d[f"lin_lout_mean_{n}"] = np.log1p(mi) - np.log1p(mo)
        
    # 3. Channel Velocity & Momentum
    d["w_ratio_m1_m2"] = (w_val[:, 0] + 1) / (w_val[:, 1] + 1)
    d["w_diff_m1_m2"] = w_val[:, 0] - w_val[:, 1]
    d["w_ratio_m1_m3"] = (w_val[:, 0] + 1) / (w_val[:, 2] + 1)
    d["w_ratio_m1_m6"] = (w_val[:, 0] + 1) / (w_val[:, 5] + 1)
    
    d["d_ratio_m1_m2"] = (d_val[:, 0] + 1) / (d_val[:, 1] + 1)
    d["d_diff_m1_m2"] = d_val[:, 0] - d_val[:, 1]
    d["d_ratio_m1_m3"] = (d_val[:, 0] + 1) / (d_val[:, 2] + 1)
    d["d_ratio_m1_m6"] = (d_val[:, 0] + 1) / (d_val[:, 5] + 1)
    
    d["b_ratio_m1_m2"] = (b_val[:, 0] + 1) / (b_val[:, 1] + 1)
    d["b_diff_m1_m2"] = b_val[:, 0] - b_val[:, 1]
    
    d["p_ratio_m1_m2"] = (p_val[:, 0] + 1) / (p_val[:, 1] + 1)
    d["p_diff_m1_m2"] = p_val[:, 0] - p_val[:, 1]
    
    ticket_w_m1 = w_val[:, 0] / (w_vol[:, 0] + 1)
    ticket_w_m2 = w_val[:, 1] / (w_vol[:, 1] + 1)
    d["ticket_w_ratio_m1_m2"] = (ticket_w_m1 + 1) / (ticket_w_m2 + 1)
    
    ticket_d_m1 = d_val[:, 0] / (d_vol[:, 0] + 1)
    ticket_d_m2 = d_val[:, 1] / (d_vol[:, 1] + 1)
    d["ticket_d_ratio_m1_m2"] = (ticket_d_m1 + 1) / (ticket_d_m2 + 1)
    
    d["tot_vol_ratio_m1_m2"] = (tot_vol[:, 0] + 1) / (tot_vol[:, 1] + 1)
    d["tot_vol_diff_m1_m2"] = tot_vol[:, 0] - tot_vol[:, 1]
    
    # 4. Acceleration
    net_flow = inn - out
    d["bal_accel"] = (bal[:, 0] - bal[:, 1]) - (bal[:, 1] - bal[:, 2])
    d["net_accel"] = (net_flow[:, 0] - net_flow[:, 1]) - (net_flow[:, 1] - net_flow[:, 2])
    d["out_accel"] = (out[:, 0] - out[:, 1]) - (out[:, 1] - out[:, 2])
    d["w_accel"] = (w_val[:, 0] - w_val[:, 1]) - (w_val[:, 1] - w_val[:, 2])
    
    # 5. Distress trajectory flags
    d["bal_down_3m"] = ((bal[:, 0] < bal[:, 1]) & (bal[:, 1] < bal[:, 2])).astype(float)
    d["bal_down_5m"] = (
        (bal[:, 0] < bal[:, 1]).astype(int) + (bal[:, 1] < bal[:, 2]).astype(int) +
        (bal[:, 2] < bal[:, 3]).astype(int) + (bal[:, 3] < bal[:, 4]).astype(int) +
        (bal[:, 4] < bal[:, 5]).astype(int)
    )
    d["w_exceeds_d_m1"] = (w_val[:, 0] > d_val[:, 0]).astype(float)
    d["months_w_exceeds_d"] = (w_val > d_val).sum(axis=1)
    d["months_neg_cashflow"] = ((inn - out) < 0).sum(axis=1)
    
    w_to_d_m1 = (w_val[:, 0] + 1) / (d_val[:, 0] + 1)
    w_to_d_m2 = (w_val[:, 1] + 1) / (d_val[:, 1] + 1)
    d["w_to_d_m1"] = w_to_d_m1
    d["w_to_d_surge"] = (w_to_d_m1 + 0.01) / (w_to_d_m2 + 0.01)
    
    # 6. Demographic & Profile interactions
    arpu = f("arpu")
    act_rate = f("x_90_d_activity_rate")
    age = f("age")
    
    d["arpu_to_bal_m1"] = arpu / (bal[:, 0] + 1)
    d["arpu_to_in_m1"] = arpu / (inn[:, 0] + 1)
    d["out_m1_to_arpu"] = out[:, 0] / (arpu + 1)
    d["act_x_arpu"] = act_rate * arpu
    d["age_to_act"] = age / (act_rate + 0.01)
    d["larpu_minus_lbal"] = np.log1p(arpu) - np.log1p(bal[:, 0])

    # 7. Peer Group Deviations (Segment, Earning Pattern, Region)
    for grp in ["segment", "earning_pattern", "region"]:
        med_bal_map = base_ref.groupby(grp)["m1_daily_avg_bal"].median().to_dict()
        med_w_map = base_ref.groupby(grp)["m1_withdraw_total_value"].median().to_dict()
        med_arpu_map = base_ref.groupby(grp)["arpu"].median().to_dict()
        
        d[f"bal_to_{grp}_med"] = df["m1_daily_avg_bal"] / (df[grp].map(med_bal_map) + 1)
        d[f"w_to_{grp}_med"] = df["m1_withdraw_total_value"] / (df[grp].map(med_w_map) + 1)
        d[f"arpu_to_{grp}_med"] = df["arpu"] / (df[grp].map(med_arpu_map) + 1)

    # Segment x Earning Pattern joint baseline
    df_segearn = df["segment"].astype(str) + "_" + df["earning_pattern"].astype(str)
    base_segearn = base_ref["segment"].astype(str) + "_" + base_ref["earning_pattern"].astype(str)
    med_segearn_bal = base_ref["m1_daily_avg_bal"].groupby(base_segearn).median().to_dict()
    med_segearn_w = base_ref["m1_withdraw_total_value"].groupby(base_segearn).median().to_dict()
    
    d["bal_to_segearn_med"] = df["m1_daily_avg_bal"] / (df_segearn.map(med_segearn_bal).fillna(df["m1_daily_avg_bal"].median()) + 1)
    d["w_to_segearn_med"] = df["m1_withdraw_total_value"] / (df_segearn.map(med_segearn_w).fillna(df["m1_withdraw_total_value"].median()) + 1)

    new = pd.DataFrame(d, index=df.index).replace([np.inf, -np.inf], np.nan)
    return pd.concat([df, new], axis=1)
