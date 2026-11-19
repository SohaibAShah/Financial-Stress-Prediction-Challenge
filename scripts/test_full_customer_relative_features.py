import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

train['cust_id'] = np.repeat(np.arange(10000), 4)
test['cust_id'] = np.repeat(np.arange(10000), 3)

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")

def compute_row_flows(df):
    f = lambda c: df[c].fillna(0).values.astype(float)
    flows = {}
    for m in range(1, 7):
        flows[f'in_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in in_ch)
        flows[f'out_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in out_ch)
        flows[f'net_m{m}'] = flows[f'in_m{m}'] - flows[f'out_m{m}']
        flows[f'bal_m{m}'] = f(f"m{m}_daily_avg_bal")
    
    # 3-month recents
    flows['in_rec3'] = (flows['in_m1'] + flows['in_m2'] + flows['in_m3']) / 3.0
    flows['out_rec3'] = (flows['out_m1'] + flows['out_m2'] + flows['out_m3']) / 3.0
    flows['net_rec3'] = flows['in_rec3'] - flows['out_rec3']
    flows['bal_rec3'] = (flows['bal_m1'] + flows['bal_m2'] + flows['bal_m3']) / 3.0
    flows['burn_rec3'] = (flows['out_rec3'] + 1.0) / (flows['in_rec3'] + 1.0)
    flows['runway_rec3'] = (flows['bal_m1'] + 1.0) / (flows['out_rec3'] + 1.0)
    return pd.DataFrame(flows, index=df.index)

fl_tr = compute_row_flows(train)
fl_te = compute_row_flows(test)

fl_tr['cust_id'] = train['cust_id']
fl_te['cust_id'] = test['cust_id']

full_fl = pd.concat([fl_tr.assign(is_train=1), fl_te.assign(is_train=0)], ignore_index=True)

# Compute Customer Historical Baselines (across all observed snapshots)
cust_baselines = full_fl.groupby('cust_id').agg({
    'bal_m1': ['mean', 'max', 'std'],
    'bal_rec3': ['mean', 'max', 'std'],
    'in_rec3': ['mean', 'max', 'std'],
    'out_rec3': ['mean', 'max', 'std'],
    'net_rec3': ['mean', 'std'],
    'burn_rec3': ['mean', 'max'],
    'runway_rec3': ['mean', 'min']
})
cust_baselines.columns = [f"cust_{col[0]}_{col[1]}" for col in cust_baselines.columns]
cust_baselines = cust_baselines.reset_index()

# Merge baselines back
fl_tr = fl_tr.merge(cust_baselines, on='cust_id', how='left')
y = train['liquidity_stress_next_30d'].values

# Build customer relative features
rel_feats = pd.DataFrame(index=train.index)

# 1. Balance ratios and deviations
rel_feats['bal_m1_to_cust_mean'] = fl_tr['bal_m1'] / (fl_tr['cust_bal_m1_mean'] + 10.0)
rel_feats['bal_m1_to_cust_max'] = fl_tr['bal_m1'] / (fl_tr['cust_bal_m1_max'] + 10.0)
rel_feats['bal_m1_zscore'] = (fl_tr['bal_m1'] - fl_tr['cust_bal_m1_mean']) / (fl_tr['cust_bal_m1_std'] + 10.0)
rel_feats['bal_drawdown_from_cust_max'] = (fl_tr['cust_bal_m1_max'] - fl_tr['bal_m1']) / (fl_tr['cust_bal_m1_max'] + 10.0)

# 2. Inflow collapse features
rel_feats['in_rec3_to_cust_mean'] = fl_tr['in_rec3'] / (fl_tr['cust_in_rec3_mean'] + 10.0)
rel_feats['in_rec3_to_cust_max'] = fl_tr['in_rec3'] / (fl_tr['cust_in_rec3_max'] + 10.0)
rel_feats['in_rec3_zscore'] = (fl_tr['in_rec3'] - fl_tr['cust_in_rec3_mean']) / (fl_tr['cust_in_rec3_std'] + 10.0)
rel_feats['in_drawdown_from_cust_max'] = (fl_tr['cust_in_rec3_max'] - fl_tr['in_rec3']) / (fl_tr['cust_in_rec3_max'] + 10.0)

# 3. Outflow surge features
rel_feats['out_rec3_to_cust_mean'] = fl_tr['out_rec3'] / (fl_tr['cust_out_rec3_mean'] + 10.0)
rel_feats['out_rec3_to_cust_max'] = fl_tr['out_rec3'] / (fl_tr['cust_out_rec3_max'] + 10.0)
rel_feats['out_rec3_zscore'] = (fl_tr['out_rec3'] - fl_tr['cust_out_rec3_mean']) / (fl_tr['cust_out_rec3_std'] + 10.0)

# 4. Net flow collapse features
rel_feats['net_rec3_to_cust_inflow'] = fl_tr['net_rec3'] / (fl_tr['cust_in_rec3_mean'] + 10.0)
rel_feats['net_rec3_zscore'] = (fl_tr['net_rec3'] - fl_tr['cust_net_rec3_mean']) / (fl_tr['cust_net_rec3_std'] + 10.0)
rel_feats['net_collapse_vs_cust_mean'] = fl_tr['net_rec3'] - fl_tr['cust_net_rec3_mean']

# 5. Burn and runway relative dynamics
rel_feats['burn_rec3_to_cust_mean'] = fl_tr['burn_rec3'] / (fl_tr['cust_burn_rec3_mean'] + 0.1)
rel_feats['runway_rec3_to_cust_mean'] = fl_tr['runway_rec3'] / (fl_tr['cust_runway_rec3_mean'] + 0.1)

print("=== CORRELATION OF ALL CUSTOMER-RELATIVE FEATURES WITH TARGET ===")
corrs = []
for c in rel_feats.columns:
    corr = np.corrcoef(rel_feats[c].fillna(0), y)[0, 1]
    corrs.append((c, corr, abs(corr)))

corrs.sort(key=lambda x: x[2], reverse=True)
for c, corr, _ in corrs:
    print(f"  {c:32s} | corr: {corr:+.5f}")
