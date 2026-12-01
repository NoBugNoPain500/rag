"""Run the flat labeled-text training pipeline; no triplet relationships are required."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
train=root/'data/splits/labeled_train.csv'; valid=root/'data/splits/labeled_valid.csv'
if not (train.exists() and valid.exists()):
    print('\n=== src.make_labeled_split ===',flush=True)
    subprocess.run([sys.executable,'-m','src.make_labeled_split'],check=True,cwd=root)
for step in ['src.train_labeled']:
    print(f'\n=== {step} ===',flush=True)
    subprocess.run([sys.executable,'-m',step],check=True,cwd=root)
