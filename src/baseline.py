import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from src.common import load_config,path,ROOT,seed_everything,add_segmented,save_json
from src.train_head import labeled

def main():
    cfg=load_config(); seed_everything(cfg['seed'])
    tr=add_segmented(pd.read_csv(path('train',cfg)),['anchor','positive'],cfg); va=add_segmented(pd.read_csv(path('valid',cfg)),['anchor','positive'],cfg)
    model=SentenceTransformer(cfg['model_name']); tx,ty=labeled(tr); vx,vy=labeled(va)
    X=model.encode(tx,batch_size=64,normalize_embeddings=True); V=model.encode(vx,batch_size=64,normalize_embeddings=True)
    best=None
    for C in cfg['head']['C_grid']:
        clf=LogisticRegression(C=C,max_iter=2000,random_state=cfg['seed']).fit(X,ty); pred=clf.predict(V)
        score=f1_score(vy,pred,average='macro',zero_division=0)
        if best is None or score>best[0]: best=(score,C,clf,pred)
    score,C,clf,pred=best; labels=list(clf.classes_)
    save_json({'accuracy':accuracy_score(vy,pred),'macro_f1':score,'selected_C':C,'classification_report':classification_report(vy,pred,labels=labels,zero_division=0,output_dict=True),'confusion_matrix':confusion_matrix(vy,pred,labels=labels).tolist(),'labels':labels},ROOT/'reports/baseline_metrics.json')
    import joblib
    out_model=ROOT/'models/baseline_head.joblib'
    out_model.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({'classifier':clf,'labels':labels,'C':C,'model_name':cfg['model_name'],'seed':cfg['seed']},out_model)
    print('Baseline valid:',score,C)
if __name__=='__main__': main()
