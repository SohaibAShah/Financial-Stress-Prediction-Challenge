import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")
df = pd.concat([train, test], axis=0, ignore_index=True)

# Group by segment and compute median balances and outflows
for grp in ["segment", "earning_pattern"]:
    med_bal = df.groupby(grp)["m1_daily_avg_bal"].transform("median")
    med_out = df.groupby(grp)["m1_withdraw_total_value"].transform("median")
    med_arpu = df.groupby(grp)["arpu"].transform("median")
    
    df[f"bal_to_{grp}_med"] = df["m1_daily_avg_bal"] / (med_bal + 1)
    df[f"w_to_{grp}_med"] = df["m1_withdraw_total_value"] / (med_out + 1)
    df[f"arpu_to_{grp}_med"] = df["arpu"] / (med_arpu + 1)
    
print("Peer group features created successfully!")
print("Sample correlations with target:")
y = train["liquidity_stress_next_30d"]
for c in ["bal_to_segment_med", "w_to_segment_med", "arpu_to_segment_med", "bal_to_earning_pattern_med"]:
    corr = df.iloc[:len(train)][c].corr(y)
    print(f"  {c:30s}: corr={corr:.4f}")
