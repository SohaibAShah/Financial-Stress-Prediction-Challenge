import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

# Check across 100 customers:
# For each customer, check all pairs of rows (r_i, r_j)
# Do any values in row r_i match any values in row r_j?
# Specifically, check transactions with specific amounts (> 0 and not round numbers)
matches = []
for cid in range(200):
    tr_c = train.iloc[cid*4 : (cid+1)*4]
    te_c = test.iloc[cid*3 : (cid+1)*3]
    full_c = pd.concat([tr_c, te_c], ignore_index=True)
    
    # Check highest_amount columns across months
    for col_type in ['deposit', 'withdraw', 'transfer_from_bank', 'paybill', 'merchantpay', 'mm_send', 'received']:
        cols = [f'm{m}_{col_type}_highest_amount' for m in range(1, 7)]
        vals = full_c[cols].values
        for r1 in range(7):
            for r2 in range(r1 + 1, 7):
                for m1 in range(6):
                    v1 = vals[r1, m1]
                    if v1 > 100.0 and v1 % 10 != 0: # non-round amount
                        for m2 in range(6):
                            v2 = vals[r2, m2]
                            if abs(v1 - v2) < 1e-4:
                                matches.append((cid, col_type, r1, m1, r2, m2, v1))

print(f"Total non-trivial amount matches found across 200 customers: {len(matches)}")
for m in matches[:20]:
    print(f"Cust {m[0]:3d} | {m[1]:15s} | Row {m[2]} m{m[3]+1} == Row {m[4]} m{m[5]+1} (val = {m[6]:.2f})")
