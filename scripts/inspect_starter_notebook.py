import json
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

for nb_name in ['StarterNotebook.ipynb', 'Final_Solution_Walkthrough.ipynb']:
    nb_path = ROOT / 'notebooks' / nb_name
    if not nb_path.exists():
        continue
    print("=" * 80)
    print(f"NOTEBOOK: {nb_name}")
    print("=" * 80)
    with open(nb_path) as f:
        nb = json.load(f)
    for i, cell in enumerate(nb['cells']):
        src = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown':
            print(f"\n[Cell {i} Markdown]:\n{src}")
        elif cell['cell_type'] == 'code':
            if any(w in src.lower() for w in ['target', 'stress', 'eval', 'metric', 'feature', 'model', 'split', 'zindi']):
                print(f"\n[Cell {i} Code Snippet]:\n{src[:400]}")
