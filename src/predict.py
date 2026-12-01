import joblib
from sentence_transformers import SentenceTransformer
from src.common import ROOT,load_config,segment_cached

_cfg=load_config(); _enc=SentenceTransformer(str(ROOT/'models/encoder_triplet')); _head=joblib.load(ROOT/'models/head.joblib'); _clf=_head['classifier']
def predict(text):
    s=segment_cached(text,_cfg); e=_enc.encode([s],normalize_embeddings=True); p=_clf.predict_proba(e)[0]
    return {'label':_clf.classes_[p.argmax()],'score':float(p.max()),'probs':dict(zip(_clf.classes_,map(float,p)))}
if __name__=='__main__':
    import sys
    if len(sys.argv)<2: raise SystemExit('Usage: python -m src.predict "question text"')
    print(predict(sys.argv[1]))
