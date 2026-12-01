import pandas as pd, torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
from sentence_transformers.evaluation import TripletEvaluator, SimilarityFunction
from src.common import load_config, path, ROOT, seed_everything, add_segmented, save_json

def main():
    cfg=load_config(); seed_everything(cfg['seed'])
    (ROOT/'reports').mkdir(parents=True,exist_ok=True)
    (ROOT/'models').mkdir(parents=True,exist_ok=True)
    tr=add_segmented(pd.read_csv(path('train',cfg)),['anchor','positive','hard_negative'],cfg)
    va=add_segmented(pd.read_csv(path('valid',cfg)),['anchor','positive','hard_negative'],cfg)
    model=SentenceTransformer(cfg['model_name'])
    if cfg['encoder']['max_seq_length']: model.max_seq_length=cfg['encoder']['max_seq_length']
    def ds(d): return Dataset.from_dict({'anchor':d.anchor_seg.tolist(),'positive':d.positive_seg.tolist(),'negative':d.hard_negative_seg.tolist()})
    evaluator=TripletEvaluator(anchors=va.anchor_seg.tolist(),positives=va.positive_seg.tolist(),negatives=va.hard_negative_seg.tolist(),main_distance_function=SimilarityFunction.COSINE,name='valid')
    baseline=evaluator(model,output_path=str(ROOT/'reports'))
    loss=losses.TripletLoss(model,distance_metric=losses.TripletDistanceMetric.COSINE,triplet_margin=cfg['encoder']['triplet_margin'])
    args=SentenceTransformerTrainingArguments(output_dir=str(ROOT/'models/_runs/encoder'),num_train_epochs=cfg['encoder']['epochs'],per_device_train_batch_size=cfg['encoder']['batch_size'],per_device_eval_batch_size=64,learning_rate=cfg['encoder']['lr'],warmup_ratio=cfg['encoder']['warmup_ratio'],fp16=torch.cuda.is_available(),eval_strategy='epoch',save_strategy='epoch',save_total_limit=2,load_best_model_at_end=True,metric_for_best_model='eval_valid_cosine_accuracy',greater_is_better=True,seed=cfg['seed'],report_to='none')
    trainer=SentenceTransformerTrainer(model=model,args=args,train_dataset=ds(tr),eval_dataset=ds(va),loss=loss,evaluator=evaluator)
    trainer.train(); final=evaluator(model,output_path=str(ROOT/'reports'))
    model.save(str(ROOT/'models/encoder_triplet'))
    save_json({'valid_triplet_before':baseline,'valid_triplet_after':final,'primary_metric':evaluator.primary_metric},ROOT/'reports/triplet_metrics.json')
    print('Triplet validation before/after:',baseline,final)
if __name__=='__main__': main()
