import pandas as pd
train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')
cols = ['m1_daily_avg_bal', 'm2_daily_avg_bal', 'm3_daily_avg_bal', 'm4_daily_avg_bal', 'm5_daily_avg_bal', 'm6_daily_avg_bal']

print("Customer 0 Train:")
print(train.iloc[:4][cols].to_string())
print("\nCustomer 0 Test:")
print(test.iloc[:3][cols].to_string())

print("\nCustomer 1 Train:")
print(train.iloc[4:8][cols].to_string())
print("\nCustomer 1 Test:")
print(test.iloc[3:6][cols].to_string())
