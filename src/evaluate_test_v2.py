"""One-shot final v2 evaluation. Run only after the model choice is frozen."""
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sentence_transformers import SentenceTransformer

from src.common import ROOT, load_config, path, add_segmented, save_json


def main():
    reports = ROOT / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    final = ROOT / 'models/final_v2'
    if not (final / 'head.joblib').is_file():
        raise FileNotFoundError('Freeze and save the selected v2 model at models/final_v2/head.joblib first')
    if not (reports / 'ablation_v2.csv').is_file():
        raise FileNotFoundError('Complete the E0–E4 ablation and save reports/ablation_v2.csv first')
    lock = reports / 'v2_test_run.lock'
    # Claim the single allowed evaluation before loading test data.
    with lock.open('x', encoding='utf-8') as f:
        f.write(datetime.now(timezone.utc).isoformat() + '\n')
    cfg = load_config()
    te = pd.read_csv(path('test', cfg))
    mapping = cfg['label_map_test_to_train']
    unknown = set(te.label) - set(mapping)
    if unknown:
        raise ValueError(f'Unknown original test labels: {sorted(unknown)}')
    te['y_true'] = te.label.map(mapping)
    te = add_segmented(te, ['query'], cfg)
    bundle = joblib.load(final / 'head.joblib')
    kind = bundle['kind']
    if kind in {'encoder', 'ensemble'}:
        enc = SentenceTransformer(str(final / bundle['encoder_path']))
        enc_probs = bundle['classifier'].predict_proba(enc.encode(te.query_seg.tolist(), batch_size=64, normalize_embeddings=True))
    if kind in {'tfidf', 'ensemble'}:
        vectorizer = joblib.load(final / 'tfidf.joblib')
        tfidf_clf = bundle.get('tfidf_classifier', bundle['classifier'])
        tfidf_probs = tfidf_clf.predict_proba(vectorizer.transform(te.query_seg.tolist()))
    if kind == 'encoder':
        classes, probs = bundle['classifier'].classes_, enc_probs
    elif kind == 'tfidf':
        classes, probs = tfidf_clf.classes_, tfidf_probs
    elif kind == 'ensemble':
        classes = bundle['classifier'].classes_
        tfidf_classes = list(tfidf_clf.classes_)
        probs = 0.5 * enc_probs + 0.5 * np.column_stack([tfidf_probs[:, tfidf_classes.index(c)] for c in classes])
    else:
        raise ValueError(f'Unknown final model kind: {kind}')
    te['y_pred'] = np.asarray(classes)[probs.argmax(axis=1)]
    te['confidence'] = probs.max(axis=1)
    labels = list(classes)
    present = sorted(set(te.y_true))
    mask = te.label != 'procedural_howto'
    non_amb = te.y_true != 'ambiguous'
    metrics = {
        'evaluated_at_utc': lock.read_text(encoding='utf-8').strip(),
        'selected_model': bundle['kind'],
        'accuracy': float(accuracy_score(te.y_true, te.y_pred)),
        'macro_f1_present_classes': float(f1_score(te.y_true, te.y_pred, labels=present, average='macro', zero_division=0)),
        'classification_report': classification_report(te.y_true, te.y_pred, labels=present, zero_division=0, output_dict=True),
        'confusion_matrix_labels': labels,
        'confusion_matrix': confusion_matrix(te.y_true, te.y_pred, labels=labels).tolist(),
        'acc_by_orig': ((te.y_pred == te.y_true).groupby(te.label).mean().round(3)).to_dict(),
        'accuracy_without_procedural_howto': float(accuracy_score(te.y_true[mask], te.y_pred[mask])),
        'amb_fp_rate': float(((te.y_pred == 'ambiguous') & non_amb).sum() / max(int(non_amb.sum()), 1)),
        'predicted_structured_agg': int((te.y_pred == 'structured_agg').sum()),
        'top_10_high_confidence_errors': te.loc[te.y_true != te.y_pred].nlargest(10, 'confidence')[['id', 'label', 'y_true', 'y_pred', 'confidence']].to_dict('records'),
        'caveats': [
            'Test data was used for v1 diagnosis; v2 test metrics may be optimistic.',
            'With n=100, the 95% accuracy interval is approximately ±8–10 percentage points.',
            'The chitchat class has only 5 test examples.',
            'Some test labels are debatable, so a perfect score is not a realistic ceiling.',
        ],
    }
    save_json(metrics, reports / 'test_metrics_v2.json')
    ablation = pd.read_csv(reports / 'ablation_v2.csv')
    ablation_md = ['| ' + ' | '.join(map(str, ablation.columns)) + ' |',
                   '|' + '|'.join(['---'] * len(ablation.columns)) + '|']
    ablation_md.extend('| ' + ' | '.join(str(v) for v in row) + ' |' for row in ablation.itertuples(index=False, name=None))
    rows = ['# Final v2 test report', '', f"Evaluation run: {metrics['evaluated_at_utc']}",
            f"Selected model: {bundle['kind']}", '', '## v2 test metrics', '',
            f"Accuracy: {metrics['accuracy']:.4f}; macro-F1: {metrics['macro_f1_present_classes']:.4f}",
            f"Accuracy without procedural_howto: {metrics['accuracy_without_procedural_howto']:.4f}",
            f"Ambiguous false-positive rate: {metrics['amb_fp_rate']:.4f}",
            f"Predicted structured_agg: {metrics['predicted_structured_agg']}", '',
            '## Ablation', '', *ablation_md, '', '## Caveats', '']
    rows += [f'- {item}' for item in metrics['caveats']]
    rows += ['', '## High-confidence errors', '', '| ID | Original label | True mapped label | Prediction | Confidence |', '|---|---|---|---|---:|']
    for err in metrics['top_10_high_confidence_errors']:
        rows.append(f"| {err['id']} | {err['label']} | {err['y_true']} | {err['y_pred']} | {err['confidence']:.4f} |")
    (reports / 'summary_v2.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    print(f"Saved final v2 evaluation; run timestamp: {metrics['evaluated_at_utc']}")


if __name__ == '__main__':
    main()
