import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')

train['cust_id'] = np.repeat(np.arange(10000), 4)
train['t_step'] = np.tile(np.arange(4), 10000)

test['cust_id'] = np.repeat(np.arange(10000), 3)
test['t_step'] = np.tile(np.arange(3), 10000)

# Check customer 0 across all 6 monthly features
c0_all_tr = train[train['cust_id'] == 0][[f'm{i}_daily_avg_bal' for i in range(1, 7)]]
print("Customer 0 in Train (rows 0, 1, 2, 3):")
print(c0_all_tr)

c0_all_te = test[test['cust_id'] == 0][[f'm{i}_daily_avg_bal' for i in range(1, 7)]]
print("\nCustomer 0 in Test (rows 0, 1, 2):")
print(c0_all_te)

# Check for customer 1 as well
c1_all_tr = train[train['cust_id'] == 1][[f'm{i}_daily_avg_bal' for i in range(1, 7)]]
print("\nCustomer 1 in Train:")
print(c1_all_tr)

c1_all_te = test[test['cust_id'] == 1][[f'm{i}_daily_avg_bal' for i in range(1, 7)]]
print("\nCustomer 1 in Test:")
print(c1_all_te)
