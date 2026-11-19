import json
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
with open(ROOT / 'src/top250_features.json') as f:
    top_feats = json.load(f)

print(f"Total features in top250_features.json: {len(top_feats)}")
print("\nFeatures containing 'log':")
for feat in top_feats:
    if 'log' in feat:
        print(" ", feat)

print("\nFeatures containing 'bal':")
for feat in top_feats:
    if 'bal' in feat:
        print(" ", feat)
