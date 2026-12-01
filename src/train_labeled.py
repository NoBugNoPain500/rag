"""Train a supervised classifier from the flat sample_id,label,text dataset."""
import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.common import ROOT, load_config, seed_everything, add_segmented, save_json


def main():
    cfg = load_config()
    seed_everything(cfg['seed'])
    split = ROOT / 'data/splits'
    train_path, valid_path = split / 'labeled_train.csv', split / 'labeled_valid.csv'
    if not train_path.is_file() or not valid_path.is_file():
        raise FileNotFoundError('Run python -m src.make_labeled_split before training')
    tr = add_segmented(pd.read_csv(train_path), ['text'], cfg)
    va = add_segmented(pd.read_csv(valid_path), ['text'], cfg)
    encoder = SentenceTransformer(cfg['model_name'])
    X = encoder.encode(tr.text_seg.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    V = encoder.encode(va.text_seg.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    y, vy = tr.label.astype(str).to_numpy(), va.label.astype(str).to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg['seed'])
    scores = {}
    for C in cfg['head']['C_grid']:
        folds = cross_val_score(LogisticRegression(C=C, max_iter=2000, random_state=cfg['seed']), X, y,
                                cv=cv, scoring='f1_macro', n_jobs=-1)
        scores[str(C)] = {'mean_macro_f1': float(folds.mean()), 'std_macro_f1': float(folds.std())}
    best_C = max(cfg['head']['C_grid'], key=lambda c: scores[str(c)]['mean_macro_f1'])
    clf = LogisticRegression(C=best_C, max_iter=2000, random_state=cfg['seed']).fit(X, y)
    pred = clf.predict(V)
    labels = list(clf.classes_)
    metrics = {
        'model': 'frozen sentence encoder + LogisticRegression',
        'train_rows': int(len(tr)), 'valid_rows': int(len(va)),
        'selected_C': float(best_C), 'cv_macro_f1': scores,
        'accuracy': float(accuracy_score(vy, pred)),
        'macro_f1': float(f1_score(vy, pred, average='macro', zero_division=0)),
        'classification_report': classification_report(vy, pred, labels=labels, zero_division=0, output_dict=True),
        'confusion_matrix_labels': labels,
        'confusion_matrix': confusion_matrix(vy, pred, labels=labels).tolist(),
    }
    model_dir = ROOT / 'models/labeled_router'
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({'classifier': clf, 'model_name': cfg['model_name'], 'kind': 'labeled_encoder_head', 'C': best_C},
                model_dir / 'head.joblib')
    save_json(metrics, ROOT / 'reports/labeled_valid_metrics.json')
    print(f"valid accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}, C={best_C}")


if __name__ == '__main__':
    main()
