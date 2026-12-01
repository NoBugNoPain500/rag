"""Create a deterministic stratified split from the flat text,label dataset."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.common import ROOT, load_config, seed_everything


def main():
    cfg = load_config()
    seed_everything(cfg['seed'])
    source = ROOT / cfg['paths']['labeled']
    if not source.is_file():
        raise FileNotFoundError(f'Missing merged labeled dataset: {source}; run python -m src.flatten_triplets first')
    df = pd.read_csv(source, keep_default_na=False)
    required = {'sample_id', 'label', 'text'}
    if not required.issubset(df.columns):
        raise ValueError(f'Flat dataset must have columns {sorted(required)}')
    if len(df) != 1800:
        raise ValueError(f'Expected the confirmed 1800-sample dataset, found {len(df)} rows')
    if df[list(required)].astype(str).apply(lambda col: col.str.strip().eq('')).any().any():
        raise ValueError('Dataset contains an empty id, label, or text')
    if df.sample_id.duplicated().any():
        raise ValueError('sample_id values must be unique')
    train, valid = train_test_split(df, test_size=0.2, random_state=cfg['seed'], stratify=df.label)
    out = ROOT / 'data/splits'
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / 'labeled_train.csv', index=False)
    valid.to_csv(out / 'labeled_valid.csv', index=False)
    print(f'train={len(train)}, valid={len(valid)}; stratified by label, seed={cfg["seed"]}')


if __name__ == '__main__':
    main()
