import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')

print("Daily avg bal statistics:")
for m in range(1, 7):
    s = train[f'm{m}_daily_avg_bal']
    print(f"m{m}: mean={s.mean():10.2f}, median={s.median():10.2f}, std={s.std():10.2f}, nulls={s.isna().sum():6d}, zero_pct={(s==0).mean():.3f}")

print("\nOutflow statistics (withdraw total value):")
for m in range(1, 7):
    s = train[f'm{m}_withdraw_total_value']
    print(f"m{m}: mean={s.mean():10.2f}, median={s.median():10.2f}, std={s.std():10.2f}, nulls={s.isna().sum():6d}")

print("\nInflow statistics (deposit total value):")
for m in range(1, 7):
    s = train[f'm{m}_deposit_total_value']
    print(f"m{m}: mean={s.mean():10.2f}, median={s.median():10.2f}, std={s.std():10.2f}, nulls={s.isna().sum():6d}")
