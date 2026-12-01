"""Validate the author-provided v2 supplemental triplet file without exposing test text."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from src.common import ROOT, load_config, path
from src.v2_common import LABELS, TEXT_COLS, labeled_texts, normalized

EXTRA = ROOT / 'data/raw/rag_router_triplets_extra.csv'
REQUIRED = {'id', 'label', 'domain', *TEXT_COLS, 'hard_negative_label'}
EXPECTED = {'single_hop': 60, 'multi_hop': 60, 'global_summary': 60, 'ambiguous': 60,
            'structured_agg': 40, 'chitchat_oos': 30}


def main():
    cfg = load_config()
    if not EXTRA.is_file():
        raise FileNotFoundError(f'Missing supplemental data file: {EXTRA}')
    extra = pd.read_csv(EXTRA, keep_default_na=False)
    v1 = pd.read_csv(path('triplets', cfg), keep_default_na=False)
    test = pd.read_csv(path('test', cfg), keep_default_na=False)  # Never emit test text.
    domains = set(v1.domain)
    errors = []
    if not REQUIRED.issubset(extra.columns):
        errors.append(f'Missing columns: {sorted(REQUIRED - set(extra.columns))}')
    else:
        if len(extra) != 310 or extra.label.value_counts().to_dict() != EXPECTED:
            errors.append(f'Expected 310 rows and label counts {EXPECTED}; got {len(extra)} rows and {extra.label.value_counts().to_dict()}')
        if not set(extra.label).issubset(LABELS) or not set(extra.hard_negative_label).issubset(LABELS):
            errors.append('Invalid labels found')
        if not set(extra.domain).issubset(domains):
            errors.append('Invalid domain found')
        if (extra[list(REQUIRED)].astype(str).apply(lambda c: c.str.strip().eq(''))).any().any():
            errors.append('Blank required cell found')
        if (extra.label == extra.hard_negative_label).any():
            errors.append('hard_negative_label must differ from label')
        counts = extra.groupby(['label', 'domain']).size().unstack(fill_value=0)
        if any((row.max() - row.min()) > 1 for _, row in counts.iterrows()):
            errors.append('Per-label domain counts differ by more than one')

        all_extra = [normalized(x) for x in extra[list(TEXT_COLS)].to_numpy().ravel()]
        v1_texts = [normalized(x) for x in v1[list(TEXT_COLS)].to_numpy().ravel()]
        test_texts = [normalized(x) for x in test['query'].astype(str)]
        if len(all_extra) != len(set(all_extra)):
            errors.append('Duplicate strings within extra data')
        if set(all_extra) & (set(v1_texts) | set(test_texts)):
            errors.append('Exact duplicate exists against v1 or test data')

        # Sparse pairwise comparisons in chunks; never log the matched strings.
        refs = v1_texts + test_texts
        vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)
        mat = vec.fit_transform(all_extra + refs)
        e, r = mat[:len(all_extra)], mat[len(all_extra):]
        for start in range(0, e.shape[0], 128):
            sims = (e[start:start + 128] @ r.T).toarray()
            if sims.size and sims.max() >= 0.80:
                errors.append('Near duplicate (character TF-IDF cosine >= 0.80) against v1/test')
                break
        v1_train = pd.read_csv(path('train', cfg))
        texts, ys = labeled_texts(v1_train, extra)
        lengths = np.array([len(str(t).split()) for t in texts])
        acc = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0), lengths.reshape(-1, 1), ys,
                              cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean()
        if acc > 0.35:
            errors.append(f'G1 failed: length-only CV accuracy {acc:.3f} > 0.35')
        g2 = {}
        for label in LABELS - {'chitchat_oos'}:
            ll = lengths[ys == label]
            g2[label] = {'le_16_ratio': float(np.mean(ll <= 16)), 'ge_26_ratio': float(np.mean(ll >= 26))}
            if g2[label]['le_16_ratio'] < 0.15 or g2[label]['ge_26_ratio'] < 0.10:
                errors.append(f'G2 failed for {label}: {g2[label]}')

        rng = np.random.RandomState(42)
        sampled = []
        for label in sorted(LABELS):
            subset = extra[extra.label == label]
            sampled.extend(subset.iloc[rng.permutation(len(subset))[:5]].to_dict('records'))
        sample_lines = ['# Extra data review sample (seed 42)', '', '| Label | ID | Anchor | Positive | Hard negative | Negative label |', '|---|---|---|---|---|---|']
        for row in sampled:
            sample_lines.append('| ' + ' | '.join(str(row[k]).replace('|', '\\|').replace('\n', ' ') for k in ('label', 'id', 'anchor', 'positive', 'hard_negative', 'hard_negative_label')) + ' |')
        sample_path = ROOT / 'reports/extra_qc_sample.md'
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_text('\n'.join(sample_lines) + '\n', encoding='utf-8')

    report = {'passed': not errors, 'errors': errors}
    if 'acc' in locals():
        report.update({'g1_length_only_cv_accuracy': float(acc), 'g2': g2,
                       'label_domain_counts': extra.groupby(['label', 'domain']).size().unstack(fill_value=0).to_dict()})
    out = ROOT / 'reports/extra_qc.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise ValueError('Supplemental data QC failed; see reports/extra_qc.json')
    print('Manual review sample: reports/extra_qc_sample.md')


if __name__ == '__main__':
    main()
