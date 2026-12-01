import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold
from src.common import load_config, path, seed_everything

def main():
    cfg=load_config(); seed_everything(cfg['seed']); df=pd.read_csv(path('triplets',cfg))
    expected={'single_hop','multi_hop','global_summary','structured_agg','ambiguous','chitchat_oos'}
    if len(df)!=600 or set(df.label.unique())!=expected: raise ValueError(f'Triplet data mismatch: n={len(df)}, labels={sorted(df.label.unique())}')
    test=pd.read_csv(path('test',cfg))
    texts=[]; owner=[]
    for i,r in df.iterrows():
        for c in ('anchor','positive','hard_negative'): texts.append(str(r[c])); owner.append(i)
    owner=np.asarray(owner)
    X=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True).fit_transform(texts)
    S=cosine_similarity(X); S[owner[:,None]==owner[None,:]]=0
    parent=list(range(len(df)))
    def find(a):
        while parent[a]!=a: parent[a]=parent[parent[a]]; a=parent[a]
        return a
    for a,b in zip(*np.where(np.triu(S)>cfg['split']['near_dup_cosine'])):
        ra,rb=find(owner[a]),find(owner[b])
        if ra!=rb: parent[ra]=rb
    groups=np.array([find(i) for i in range(len(df))])
    strat=(df.label+'|'+df.domain).values
    sgkf=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=cfg['seed'])
    ti,vi=next(sgkf.split(df,strat,groups))
    tr,va=df.iloc[ti].copy(),df.iloc[vi].copy()
    ratio=len(va)/len(df)
    assert .18<=ratio<=.22, f'valid ratio {ratio:.3f} outside 0.18–0.22; grouping and stratification incompatible'
    assert set(tr.label)==set(va.label)
    cols=['anchor','positive','hard_negative']
    assert not (set(tr[cols].to_numpy().ravel()) & set(va[cols].to_numpy().ravel()))
    assert not (set(df[cols].to_numpy().ravel()) & set(test['query'].astype(str)))
    out_train,out_valid=path('train',cfg),path('valid',cfg)
    out_train.parent.mkdir(parents=True,exist_ok=True)
    tr.to_csv(out_train,index=False); va.to_csv(out_valid,index=False)
    print(f'train={len(tr)} valid={len(va)} ratio={ratio:.3f}')
    print(pd.crosstab(va.label,va.domain)); print('valid ids:',','.join(va.id.astype(str)))
if __name__=='__main__': main()
