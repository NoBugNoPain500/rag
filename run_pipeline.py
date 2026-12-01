"""Run stages in order; preserve an existing locked train/valid split."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
train=root/'data/splits/train.csv'; valid=root/'data/splits/valid.csv'
if not (train.exists() and valid.exists()):
    print('\n=== src.make_split ===',flush=True)
    subprocess.run([sys.executable,'-m','src.make_split'],check=True,cwd=root)
for step in ['src.baseline','src.train_encoder','src.train_head','src.evaluate_test']:
    print(f'\n=== {step} ===',flush=True)
    subprocess.run([sys.executable,'-m',step],check=True,cwd=root)
