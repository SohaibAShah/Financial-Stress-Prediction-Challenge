import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
target = "liquidity_stress_next_30d"

pd.set_option("display.max_columns", 10)
pd.set_option("display.width", 1000)

for ch in ["merchantpay_total_value", "merchantpay_volume", "merchantpay_merchants", "paybill_total_value", "paybill_volume"]:
    cols = [f"m{m}_{ch}" for m in [6, 5, 4, 3, 2, 1] if f"m{m}_{ch}" in train.columns]
    if len(cols) == 6:
        print(f"\n--- {ch} trajectory (m6 -> m1) ---")
        print(train.groupby(target)[cols].mean())
        print("Correlations:")
        print(train[cols].apply(lambda s: s.corr(train[target])))
