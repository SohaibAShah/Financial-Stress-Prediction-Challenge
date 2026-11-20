import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

def extract_breakthrough_signals(df):
    f = pd.DataFrame()
    
    # Total Inflow per month
    inflows = []
    outflows = []
    burns = []
    
    for m in range(1, 7):
        in_m = (df[f'm{m}_deposit_total_value'].fillna(0) + 
                df[f'm{m}_received_total_value'].fillna(0) + 
                df[f'm{m}_transfer_from_bank_total_value'].fillna(0))
        out_m = (df[f'm{m}_withdraw_total_value'].fillna(0) + 
                 df[f'm{m}_paybill_total_value'].fillna(0) + 
                 df[f'm{m}_merchantpay_total_value'].fillna(0) + 
                 df[f'm{m}_mm_send_total_value'].fillna(0))
        bal_m = df[f'm{m}_daily_avg_bal'].fillna(0)
        
        inflows.append(in_m)
        outflows.append(out_m)
        burn_m = (out_m - in_m) / (np.maximum(bal_m, 0) + 1.0)
        burns.append(burn_m)
    
    # 1. Net Burn Rates
    f['net_burn_m1'] = burns[0]
    f['net_burn_m2'] = burns[1]
    f['net_burn_acceleration'] = burns[0] - burns[1]
    
    # 2. Runway in Months
    f['runway_months_m1'] = np.maximum(df['m1_daily_avg_bal'].fillna(0), 0) / (np.maximum(outflows[0], 0) + 1.0)
    f['runway_months_m2'] = np.maximum(df['m2_daily_avg_bal'].fillna(0), 0) / (np.maximum(outflows[1], 0) + 1.0)
    f['runway_decay'] = f['runway_months_m1'] - f['runway_months_m2']
    
    # 3. Liquidity Compression Ratio
    # Outflow / Inflow ratio in M1
    f['outflow_to_inflow_m1'] = outflows[0] / (inflows[0] + 1.0)
    f['outflow_to_inflow_m2'] = outflows[1] / (inflows[1] + 1.0)
    f['outflow_to_inflow_spike'] = f['outflow_to_inflow_m1'] / (f['outflow_to_inflow_m2'] + 0.01)
    
    # 4. Cash Withdrawal Dominance (Panic withdrawal indicator)
    # Does the customer rush to withdraw cash via agents rather than pay bills?
    f['cash_withdraw_ratio_m1'] = df['m1_withdraw_total_value'].fillna(0) / (outflows[0] + 1.0)
    f['cash_withdraw_ratio_m2'] = df['m2_withdraw_total_value'].fillna(0) / (outflows[1] + 1.0)
    f['cash_withdraw_spike'] = f['cash_withdraw_ratio_m1'] - f['cash_withdraw_ratio_m2']
    
    # 5. Counterparty Diversity Collapse
    cp_m1 = (df['m1_deposit_agents'].fillna(0) + df['m1_received_senders'].fillna(0) + 
             df['m1_withdraw_agents'].fillna(0) + df['m1_merchantpay_merchants'].fillna(0) + 
             df['m1_paybill_companies'].fillna(0) + df['m1_mm_send_recipients'].fillna(0))
    cp_m2 = (df['m2_deposit_agents'].fillna(0) + df['m2_received_senders'].fillna(0) + 
             df['m2_withdraw_agents'].fillna(0) + df['m2_merchantpay_merchants'].fillna(0) + 
             df['m2_paybill_companies'].fillna(0) + df['m2_mm_send_recipients'].fillna(0))
    f['cp_diversity_m1'] = cp_m1
    f['cp_diversity_decay'] = (cp_m1 - cp_m2) / (cp_m2 + 1.0)
    
    # 6. Balance-to-ARPU Solvency
    arpu = np.maximum(df['arpu'].fillna(df['arpu'].median()), 0)
    f['bal_to_arpu_m1'] = np.maximum(df['m1_daily_avg_bal'].fillna(0), 0) / (arpu + 1.0)
    f['bal_to_arpu_m2'] = np.maximum(df['m2_daily_avg_bal'].fillna(0), 0) / (arpu + 1.0)
    f['bal_to_arpu_decay'] = f['bal_to_arpu_m1'] - f['bal_to_arpu_m2']
    
    # 7. Total 6-Month Inflow Volatility and Balance Drift
    in_mat = np.column_stack([inf.values for inf in inflows])
    f['inflow_cv_6m'] = np.std(in_mat, axis=1) / (np.mean(in_mat, axis=1) + 1.0)
    
    bals = np.column_stack([df[f'm{m}_daily_avg_bal'].fillna(0).values for m in range(1, 7)])
    f['bal_trend_3m_vs_6m'] = (np.mean(bals[:, :3], axis=1) - np.mean(bals[:, 3:], axis=1)) / (np.abs(np.mean(bals[:, 3:], axis=1)) + 1.0)
    
    return f

print("Extracting breakthrough signals on Train...")
F_tr = extract_breakthrough_signals(train)

print(f"\n{'Feature Name':35s} | {'Correlation':12s} | {'p-value':12s}")
print("-" * 65)
for col in F_tr.columns:
    val = F_tr[col].fillna(0).replace([np.inf, -np.inf], 0).values
    r, p = pearsonr(val, y)
    print(f"{col:35s} | {r:+12.5f} | {p:12.4e}")
