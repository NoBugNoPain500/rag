import pandas as pd, numpy as np, joblib
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from src.common import load_config,path,ROOT,seed_everything,add_segmented,save_json

def main():
    cfg=load_config(); seed_everything(cfg['seed']); te=pd.read_csv(path('test',cfg)); mp=cfg['label_map_test_to_train']
    unknown=set(te.label)-set(mp)
    if unknown: raise ValueError(f'Unknown test labels: {unknown}')
    te['y_true']=te.label.map(mp)
    te=add_segmented(te,['query'],cfg)
    head=joblib.load(ROOT/'models/head.joblib'); clf=head['classifier']; enc=SentenceTransformer(str(ROOT/head['encoder_path']))
    emb=enc.encode(te.query_seg.tolist(),batch_size=64,normalize_embeddings=True); proba=clf.predict_proba(emb)
    te['y_pred']=clf.classes_[proba.argmax(1)]; te['confidence']=proba.max(1)
    labels=list(clf.classes_); present=sorted(set(te.y_true))
    metrics={'accuracy':accuracy_score(te.y_true,te.y_pred),'macro_f1_present_classes':f1_score(te.y_true,te.y_pred,labels=present,average='macro',zero_division=0),'classification_report':classification_report(te.y_true,te.y_pred,labels=present,zero_division=0,output_dict=True),'confusion_matrix_labels':labels,'confusion_matrix':confusion_matrix(te.y_true,te.y_pred,labels=labels).tolist(),'by_original_label':pd.crosstab(te.label,te.y_pred).to_dict(),'predicted_structured_agg':int((te.y_pred=='structured_agg').sum()),'top_10_high_confidence_errors':te.loc[te.y_true!=te.y_pred].nlargest(10,'confidence')[['id','query','label','y_true','y_pred','confidence']].to_dict('records'),'procedural_howto_mapping_assumption':'procedural_howto → single_hop; assumed because training data has no dedicated procedure label','structured_agg_note':'No test support; its predictions are counted above.'}
    save_json(metrics,ROOT/'reports/test_metrics.json'); te.to_csv(ROOT/'reports/test_predictions.csv',index=False)
    pd.DataFrame(confusion_matrix(te.y_true,te.y_pred,labels=labels),index=labels,columns=labels).to_csv(ROOT/'reports/test_confusion_matrix.csv')
    # Matched baseline evaluation: same test set, same label map, C already selected on valid.
    base=joblib.load(ROOT/'models/baseline_head.joblib'); base_enc=SentenceTransformer(base['model_name'])
    base_emb=base_enc.encode(te.query_seg.tolist(),batch_size=64,normalize_embeddings=True)
    base_pred=base['classifier'].predict(base_emb); base_labels=list(base['classifier'].classes_)
    baseline_metrics={'accuracy':accuracy_score(te.y_true,base_pred),'macro_f1_present_classes':f1_score(te.y_true,base_pred,labels=present,average='macro',zero_division=0),'selected_C_on_valid':base['C'],'labels':base_labels}
    save_json({'baseline':baseline_metrics,'fine_tuned':metrics},ROOT/'reports/baseline_vs_finetuned_test.json')
    print('Baseline vs fine-tuned test:',baseline_metrics,metrics['accuracy'],metrics['macro_f1_present_classes'])
if __name__=='__main__': main()
