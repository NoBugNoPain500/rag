import joblib
from sentence_transformers import SentenceTransformer
from src.common import ROOT,load_config,segment_cached

_cfg=load_config()
_labeled_head=ROOT/'models/labeled_router/head.joblib'
_final=ROOT/'models/final_v2'
if _labeled_head.is_file():
    _head=joblib.load(_labeled_head)
    _clf=_head['classifier']
    _enc=SentenceTransformer(_head['model_name'])
    _tfidf=None
elif (_final/'head.joblib').is_file():
    _head=joblib.load(_final/'head.joblib')
    _clf=_head['classifier']
    _enc=SentenceTransformer(str(_final/_head['encoder_path'])) if _head['kind'] in {'encoder', 'ensemble'} else None
    _tfidf=joblib.load(_final/'tfidf.joblib') if _head['kind'] in {'tfidf', 'ensemble'} else None
else:
    # Backward compatibility while the v2 final model has not been produced.
    _enc=SentenceTransformer(str(ROOT/'models/encoder_triplet')); _head=joblib.load(ROOT/'models/head.joblib'); _clf=_head['classifier']
    _tfidf=None
def predict(text):
    s=segment_cached(text,_cfg)
    if _head.get('kind') == 'tfidf':
        p=_clf.predict_proba(_tfidf.transform([s]))[0]
    elif _head.get('kind') == 'ensemble':
        pe=_clf.predict_proba(_enc.encode([s],normalize_embeddings=True))[0]
        pt=_head['tfidf_classifier'].predict_proba(_tfidf.transform([s]))[0]
        probs={label: 0.5*pe[list(_clf.classes_).index(label)] + 0.5*pt[list(_head['tfidf_classifier'].classes_).index(label)] for label in _clf.classes_}
        p=[probs[label] for label in _clf.classes_]
    else:
        e=_enc.encode([s],normalize_embeddings=True) if _enc is not None else s
        p=_clf.predict_proba(e)[0]
    return {'label':_clf.classes_[p.argmax()],'score':float(p.max()),'probs':dict(zip(_clf.classes_,map(float,p)))}
if __name__=='__main__':
    import sys
    if len(sys.argv)<2: raise SystemExit('Usage: python -m src.predict "question text"')
    print(predict(sys.argv[1]))
