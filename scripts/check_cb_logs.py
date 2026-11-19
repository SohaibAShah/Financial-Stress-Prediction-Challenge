import glob
import os

cat_dirs = sorted(glob.glob('catboost_info*'))
print("CatBoost dirs:", cat_dirs)
for d in cat_dirs:
    log_files = glob.glob(os.path.join(d, '*.tsv')) + glob.glob(os.path.join(d, '*.txt'))
    print(d, log_files)
