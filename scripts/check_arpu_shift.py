import pandas as pd
import numpy as np

train = pd.read_csv("/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv")
test = pd.read_csv("/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv")

print("Train ARPU mean:", train["arpu"].mean(), "std:", train["arpu"].std())
print("Test ARPU mean: ", test["arpu"].mean(), "std:", test["arpu"].std())

print("Train head 5000 ARPU mean:", train["arpu"].iloc[:5000].mean())
print("Test head 5000 ARPU mean: ", test["arpu"].iloc[:5000].mean())
