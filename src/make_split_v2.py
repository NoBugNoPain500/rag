"""Create the realistic dev split from extra data only; v1 splits remain untouched."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from src.common import ROOT, load_config, path
from src.v2_common import LABELS, TEXT_COLS, grouped_rows, normalized


def main():
    cfg = load_config()
    extra_path = ROOT / 'data/raw/rag_router_triplets_extra.csv'
    if not extra_path.is_file():
        raise FileNotFoundError(f'Missing supplemental data: {extra_path}; run QC after authoring it.')
    extra = pd.read_csv(extra_path)
    if not (ROOT / 'reports/extra_qc.json').is_file():
        raise RuntimeError('Run python -m src.qc_extra and pass QC before making the v2 split.')
    groups = grouped_rows(extra, cfg['split']['near_dup_cosine'])
    keys = (extra.label.astype(str) + '|' + extra.domain.astype(str)).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=cfg['seed'])
    dev_indices = []
    for fold, (_, dev) in enumerate(splitter.split(extra, keys, groups)):
        if fold == 3:
            break
        dev_indices.extend(dev.tolist())
    dev_indices = np.array(sorted(set(dev_indices)), dtype=int)
    dev = extra.iloc[dev_indices].copy()
    train = extra.drop(extra.index[dev_indices]).copy()
    if not 0.25 <= len(dev) / len(extra) <= 0.35:
        raise ValueError(f'Grouped three-fold dev ratio {len(dev)/len(extra):.3f} outside 0.25–0.35')
    if set(dev.label) != LABELS:
        raise ValueError(f'dev_realistic missing labels: {sorted(LABELS - set(dev.label))}')

    # Verify character-level leakage against the complete v2 training rows, without text output.
    v1 = pd.read_csv(path('train', cfg))
    train_v2 = pd.concat([v1, train], ignore_index=True)
    dev_texts = [normalized(x) for x in dev[list(TEXT_COLS)].to_numpy().ravel()]
    train_texts = [normalized(x) for x in train_v2[list(TEXT_COLS)].to_numpy().ravel()]
    if set(dev_texts) & set(train_texts):
        raise ValueError('Exact text leakage between dev_realistic and train_v2')
    all_texts = dev_texts + train_texts
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)
    mat = vec.fit_transform(all_texts)
    d, t = mat[:len(dev_texts)], mat[len(dev_texts):]
    for start in range(0, d.shape[0], 128):
        if (d[start:start + 128] @ t.T).max() >= cfg['split']['near_dup_cosine']:
            raise ValueError('Near duplicate leakage between dev_realistic and train_v2')

    out = ROOT / 'data/splits'
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / 'extra_train.csv', index=False)
    dev.to_csv(out / 'dev_realistic.csv', index=False)
    print(f'Grouping: StratifiedGroupKFold n_splits=10, folds 0–2 assigned to dev; extra_train={len(train)}, dev_realistic={len(dev)}')


if __name__ == '__main__':
    main()
