import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sentence_transformers import SentenceTransformer
from src.common import load_config,path,ROOT,seed_everything,add_segmented,save_json

def labeled(df):
    xs=df.anchor_seg.tolist()+df.positive_seg.tolist(); ys=df.label.tolist()*2
    return xs,ys
def main():
    cfg=load_config(); seed_everything(cfg['seed'])
    tr=add_segmented(pd.read_csv(path('train',cfg)),['anchor','positive'],cfg); va=add_segmented(pd.read_csv(path('valid',cfg)),['anchor','positive'],cfg)
    enc=SentenceTransformer(str(ROOT/'models/encoder_triplet'))
    tx,ty=labeled(tr); vx,vy=labeled(va)
    txe=enc.encode(tx,batch_size=64,normalize_embeddings=True); vxe=enc.encode(vx,batch_size=64,normalize_embeddings=True)
    best=None
    for C in cfg['head']['C_grid']:
        clf=LogisticRegression(C=C,max_iter=2000,random_state=cfg['seed']).fit(txe,ty)
        pred=clf.predict(vxe); score=f1_score(vy,pred,average='macro',zero_division=0)
        if best is None or score>best[0]: best=(score,C,clf,pred)
        print(f'C={C}: valid macro-F1={score:.4f}')
    score,C,clf,pred=best; labels=list(clf.classes_)
    report=classification_report(vy,pred,labels=labels,zero_division=0,output_dict=True)
    metrics={'accuracy':accuracy_score(vy,pred),'macro_f1':score,'selected_C':C,'classification_report':report,'confusion_matrix':confusion_matrix(vy,pred,labels=labels).tolist(),'labels':labels,'fit_train_plus_valid':False}
    save_json(metrics,ROOT/'reports/valid_metrics.json')
    import joblib
    out_model=ROOT/'models/head.joblib'
    out_model.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({'classifier':clf,'labels':labels,'C':C,'encoder_path':'models/encoder_triplet','seed':cfg['seed'],'label_map_test_to_train':cfg['label_map_test_to_train']},out_model)
    print(metrics)
if __name__=='__main__': main()
