import pandas as pd
import numpy as np

sub = pd.read_csv("submissions/sub_grand_ensemble_v345_calibrated.csv")
p = sub["Target"]

print(f"Total test rows: {len(p)}")
print(f"Rows with p < 0.010 (confident 0): {(p < 0.010).sum():,} ({(p < 0.010).mean():.1%})")
print(f"Rows with p < 0.005 (super confident 0): {(p < 0.005).sum():,} ({(p < 0.005).mean():.1%})")
print(f"Rows with p > 0.900 (confident 1): {(p > 0.900).sum():,} ({(p > 0.900).mean():.1%})")
print(f"Rows with p > 0.950 (super confident 1): {(p > 0.950).sum():,} ({(p > 0.950).mean():.1%})")
