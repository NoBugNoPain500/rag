"""Shared paths and data helpers for the v2 router workflow."""
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.common import ROOT, load_config, path

LABELS = {'single_hop', 'multi_hop', 'global_summary', 'structured_agg', 'ambiguous', 'chitchat_oos'}
TEXT_COLS = ('anchor', 'positive', 'hard_negative')


def normalized(value):
    return unicodedata.normalize('NFC', str(value)).strip().lower()


def grouped_rows(df, threshold=0.80):
    """Return connected-component ids; similar strings in rows stay together."""
    texts, owners = [], []
    for i, row in df.reset_index(drop=True).iterrows():
        for col in TEXT_COLS:
            texts.append(str(row[col]))
            owners.append(i)
    if not texts:
        return np.array([], dtype=int)
    matrix = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True).fit_transform(texts)
    sim = cosine_similarity(matrix)
    owners = np.asarray(owners)
    sim[owners[:, None] == owners[None, :]] = 0
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(*np.where(np.triu(sim) >= threshold)):
        ra, rb = find(owners[a]), find(owners[b])
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(len(df))])


def labeled_texts(v1, extra):
    texts = list(v1.anchor.astype(str)) + list(v1.positive.astype(str))
    labels = list(v1.label.astype(str)) * 2
    texts += list(extra.anchor.astype(str)) + list(extra.positive.astype(str)) + list(extra.hard_negative.astype(str))
    labels += list(extra.label.astype(str)) * 2 + list(extra.hard_negative_label.astype(str))
    return texts, np.asarray(labels)


def raw_paths():
    cfg = load_config()
    return path('triplets', cfg), path('test', cfg)
