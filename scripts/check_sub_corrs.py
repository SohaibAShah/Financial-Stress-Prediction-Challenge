import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s_v234 = pd.read_csv(ROOT / "submissions/sub_ensemble_multi_generation_v234.csv")["Target"]
s_v345 = pd.read_csv(ROOT / "submissions/sub_grand_ensemble_v345_calibrated.csv")["Target"]
s_v6 = pd.read_csv(ROOT / "submissions/sub_ensemble_v6_calibrated.csv")["Target"]
s_v456 = pd.read_csv(ROOT / "submissions/sub_grand_v456_super_ensemble.csv")["Target"]

df = pd.DataFrame({"v234_best_lb": s_v234, "v345": s_v345, "v6_standalone": s_v6, "v456_grand": s_v456})
print("Correlation Matrix:")
print(df.corr().round(4))
print("\nMean Predictions:")
print(df.mean().round(5))
