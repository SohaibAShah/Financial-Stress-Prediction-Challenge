import numpy as np
import pandas as pd


def create_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering specifically tailored for mobile money liquidity stress prediction.
    Extracts cash flows, burn rates, temporal trends, volatility, and profile interactions.
    Constructed using a clean dictionary to ensure zero DataFrame fragmentation.
    """
    months = [1, 2, 3, 4, 5, 6]
    new_cols = {}
    
    # Cross-feature categorical interaction
    new_cols["seg_earn"] = df["segment"].astype(str) + "_" + df["earning_pattern"].astype(str)
    new_cols["gender_region"] = df["gender"].astype(str) + "_" + df["region"].astype(str)
    
    # 1. Monthly aggregated cash flows
    for m in months:
        inflow_vals = [f"m{m}_deposit_total_value", f"m{m}_received_total_value", f"m{m}_transfer_from_bank_total_value"]
        inflow_vols = [f"m{m}_deposit_volume", f"m{m}_received_volume", f"m{m}_transfer_from_bank_volume"]
        
        outflow_vals = [f"m{m}_withdraw_total_value", f"m{m}_paybill_total_value", 
                        f"m{m}_merchantpay_total_value", f"m{m}_mm_send_total_value"]
        outflow_vols = [f"m{m}_withdraw_volume", f"m{m}_paybill_volume", 
                        f"m{m}_merchantpay_volume", f"m{m}_mm_send_volume"]
        
        inflow_val_s = df[[c for c in inflow_vals if c in df.columns]].sum(axis=1)
        outflow_val_s = df[[c for c in outflow_vals if c in df.columns]].sum(axis=1)
        inflow_vol_s = df[[c for c in inflow_vols if c in df.columns]].sum(axis=1)
        outflow_vol_s = df[[c for c in outflow_vols if c in df.columns]].sum(axis=1)
        
        new_cols[f"m{m}_inflow_val"] = inflow_val_s
        new_cols[f"m{m}_outflow_val"] = outflow_val_s
        new_cols[f"m{m}_inflow_vol"] = inflow_vol_s
        new_cols[f"m{m}_outflow_vol"] = outflow_vol_s
        
        # Net flow and Burn Ratio
        new_cols[f"m{m}_net_flow"] = inflow_val_s - outflow_val_s
        new_cols[f"m{m}_burn_ratio"] = outflow_val_s / (inflow_val_s + 1.0)
        
        # Balance coverage (how many days of daily outflow does the average balance cover)
        daily_outflow = outflow_val_s / 30.0
        new_cols[f"m{m}_bal_coverage_days"] = df[f"m{m}_daily_avg_bal"] / (daily_outflow + 1.0)
        new_cols[f"m{m}_bal_to_inflow"] = df[f"m{m}_daily_avg_bal"] / (inflow_val_s + 1.0)

    # 2. Aggregations across all 6 months (Summary stats)
    for prefix in ['daily_avg_bal', 'deposit_total_value', 'withdraw_total_value', 'paybill_total_value']:
        cols = [df[f"m{m}_{prefix}"] for m in months if f"m{m}_{prefix}" in df.columns]
        if len(cols) == 6:
            mat = pd.concat(cols, axis=1)
            mean_s = mat.mean(axis=1)
            std_s = mat.std(axis=1)
            new_cols[f"mean_{prefix}"] = mean_s
            new_cols[f"std_{prefix}"] = std_s
            new_cols[f"min_{prefix}"] = mat.min(axis=1)
            new_cols[f"max_{prefix}"] = mat.max(axis=1)
            new_cols[f"sum_{prefix}"] = mat.sum(axis=1)
            new_cols[f"cv_{prefix}"] = std_s / (mean_s.abs() + 1.0)

    for prefix in ['inflow_val', 'outflow_val', 'net_flow']:
        cols = [new_cols[f"m{m}_{prefix}"] for m in months]
        mat = pd.concat(cols, axis=1)
        mean_s = mat.mean(axis=1)
        std_s = mat.std(axis=1)
        new_cols[f"mean_{prefix}"] = mean_s
        new_cols[f"std_{prefix}"] = std_s
        new_cols[f"min_{prefix}"] = mat.min(axis=1)
        new_cols[f"max_{prefix}"] = mat.max(axis=1)
        new_cols[f"sum_{prefix}"] = mat.sum(axis=1)
        new_cols[f"cv_{prefix}"] = std_s / (mean_s.abs() + 1.0)

    # 3. Trends & Velocity (Momentum between recent m1 and earlier months)
    new_cols["bal_diff_m1_m2"] = df["m1_daily_avg_bal"] - df["m2_daily_avg_bal"]
    new_cols["bal_ratio_m1_m2"] = (df["m1_daily_avg_bal"] + 1.0) / (df["m2_daily_avg_bal"] + 1.0)
    new_cols["bal_diff_m1_m3"] = df["m1_daily_avg_bal"] - df["m3_daily_avg_bal"]
    new_cols["bal_diff_m1_m6"] = df["m1_daily_avg_bal"] - df["m6_daily_avg_bal"]
    new_cols["bal_ratio_m1_m6"] = (df["m1_daily_avg_bal"] + 1.0) / (df["m6_daily_avg_bal"] + 1.0)
    new_cols["bal_recent_vs_mean"] = (df["m1_daily_avg_bal"] + 1.0) / (new_cols["mean_daily_avg_bal"] + 1.0)
    
    # Inflow and Outflow momentum
    new_cols["inflow_diff_m1_m2"] = new_cols["m1_inflow_val"] - new_cols["m2_inflow_val"]
    new_cols["inflow_ratio_m1_m2"] = (new_cols["m1_inflow_val"] + 1.0) / (new_cols["m2_inflow_val"] + 1.0)
    new_cols["outflow_diff_m1_m2"] = new_cols["m1_outflow_val"] - new_cols["m2_outflow_val"]
    new_cols["outflow_ratio_m1_m2"] = (new_cols["m1_outflow_val"] + 1.0) / (new_cols["m2_outflow_val"] + 1.0)
    new_cols["netflow_diff_m1_m2"] = new_cols["m1_net_flow"] - new_cols["m2_net_flow"]
    
    # 4. Stress and Distress Counts
    netflow_mat = pd.concat([new_cols[f"m{m}_net_flow"] for m in months], axis=1)
    new_cols["months_negative_cashflow"] = (netflow_mat < 0).sum(axis=1)
    
    new_cols["bal_drop_steps"] = (
        (df["m1_daily_avg_bal"] < df["m2_daily_avg_bal"]).astype(int) +
        (df["m2_daily_avg_bal"] < df["m3_daily_avg_bal"]).astype(int) +
        (df["m3_daily_avg_bal"] < df["m4_daily_avg_bal"]).astype(int) +
        (df["m4_daily_avg_bal"] < df["m5_daily_avg_bal"]).astype(int) +
        (df["m5_daily_avg_bal"] < df["m6_daily_avg_bal"]).astype(int)
    )
    
    inflow_vol_mat = pd.concat([new_cols[f"m{m}_inflow_vol"] for m in months], axis=1)
    new_cols["months_zero_inflow"] = (inflow_vol_mat == 0).sum(axis=1)
    
    # 5. Customer Profile interaction ratios
    new_cols["arpu_to_bal"] = df["arpu"] / (df["m1_daily_avg_bal"] + 1.0)
    new_cols["arpu_to_inflow"] = df["arpu"] / (new_cols["m1_inflow_val"] + 1.0)
    new_cols["activity_rate_x_arpu"] = df["x_90_d_activity_rate"] * df["arpu"]
    new_cols["age_to_activity"] = df["age"] / (df["x_90_d_activity_rate"] + 0.01)

    new_df = pd.DataFrame(new_cols, index=df.index)
    result_df = pd.concat([df.copy(), new_df], axis=1)
    return result_df


def prepare_datasets(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Applies feature engineering and categorical encoding consistently to train and test sets.
    """
    print("Engineering features on train set...", flush=True)
    train_feat = create_engineered_features(train_df)
    print("Engineering features on test set...", flush=True)
    test_feat = create_engineered_features(test_df)
    
    cat_cols = ['gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'seg_earn', 'gender_region']
    
    freq_cols_train = {}
    freq_cols_test = {}
    
    for col in cat_cols:
        freq = train_feat[col].value_counts(normalize=True).to_dict()
        freq_cols_train[f"{col}_freq"] = train_feat[col].map(freq).fillna(0)
        freq_cols_test[f"{col}_freq"] = test_feat[col].map(freq).fillna(0)
        
        # Label / Category encoding for GBDTs
        train_feat[col] = train_feat[col].astype('category')
        test_feat[col] = pd.Categorical(test_feat[col], categories=train_feat[col].cat.categories)

    # Concat frequency columns at once
    train_feat = pd.concat([train_feat, pd.DataFrame(freq_cols_train, index=train_feat.index)], axis=1)
    test_feat = pd.concat([test_feat, pd.DataFrame(freq_cols_test, index=test_feat.index)], axis=1)

    return train_feat, test_feat, cat_cols
