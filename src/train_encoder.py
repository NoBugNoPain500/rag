"""Compatibility notice for the retired triplet-training stage."""

def main():
    raise RuntimeError(
        'Triplet fine-tuning was removed because labeled_texts.csv intentionally has no triplet links. '
        'Run python -m src.train_labeled to train the classifier from sample_id,label,text rows.'
    )


if __name__ == '__main__':
    main()
