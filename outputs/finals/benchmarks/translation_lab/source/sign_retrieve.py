"""Retrieve complete sentences with local landmark matches and supervised similarity."""
from itertools import combinations
import json

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

from sign_lab import OUT,DATA,log,dataset,stage,t1_splits,evaluate_t1,digest


def local_cost(x):
    # A frame can match a different phase of the sentence. Compute direct, local,
    # and bidirectional nearest-frame distances separately for each body region.
    n,t,d = x.shape
    flat = x.reshape(-1,d)
    s = (flat*flat).sum(1)
    D = np.maximum(s[:,None]+s[None,:]-2*(flat@flat.T),0)
    D = np.sqrt(D.reshape(n,t,n,t).transpose(0,2,1,3)/d)
    diag = np.diagonal(D,axis1=2,axis2=3)
    nearest = D.min(-1)
    good = np.partition(nearest,3,axis=-1)[:,:,:4].mean(-1)
    seg = [np.minimum(D[:,:,i:i+4,i:i+4].min(-1).mean(-1),
                      D[:,:,i:i+4,i:i+4].min(-2).mean(-1)) for i in (0,4,8)]
    out = [diag.mean(-1),diag.min(-1),nearest.mean(-1),nearest.mean(-1).T,
           good,good.T,*seg]
    for a in [x.mean(1),x.std(1),np.abs(np.diff(x,axis=1)).mean(1)]:
        out.append(cdist(a,a)/np.sqrt(d))
    return np.stack(out,axis=-1).astype('f')


def features(raw):
    # Block boundaries correspond to the streams in finals_alignment.extract().
    dims = [8,4]+[2,2,2,2,60,45,20,10,15,15]*2+[2,1,40]
    assert sum(dims)==raw.shape[-1]
    splits = np.split(raw,np.cumsum(dims)[:-1],axis=-1)
    blocks = [[0,1],[2,4,5],[3,13],[6],[7],[8,9],[12,14],[16,17],[18,19],[22,23],[24]]
    output = []
    for ids in blocks:
        x = np.concatenate([splits[i] for i in ids],axis=-1).reshape(len(raw),12,5,-1).mean(2)
        output.append(local_cost(x))
    return np.concatenate(output,axis=2)


def train_predict(feat,train,fit,valid):
    # Learn to predict language overlap using only pairs within this fold's training set.
    bank = train.iloc[fit].phrase.to_numpy()
    labels = np.zeros((len(fit),len(fit)))
    for mode,ns,weight in [('char',(2,5),.45),('word',(1,2),.55)]:
        tf = TfidfVectorizer(analyzer=mode,ngram_range=ns,tokenizer=str.split if mode=='word' else None,
                             token_pattern=None,lowercase=False,sublinear_tf=True).fit_transform(bank)
        labels += (tf@tf.T).toarray()*weight
    a,b = np.where(~np.eye(len(fit),dtype=bool))
    y = labels[a,b]
    model = HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=9,l2_regularization=2.,
                 learning_rate=.075,early_stopping=False,random_state=42,min_samples_leaf=35)
    model.fit(feat[fit[a],fit[b]],y,sample_weight=1+6*y)
    scores = model.predict(feat[valid[:,None],fit].reshape(-1,feat.shape[-1])).reshape(len(valid),-1)
    return bank[scores.argmax(1)].tolist(),scores


def main():
    train,test,raw = dataset('T1')
    path = OUT/'phrase_distances.npy'
    if not path.exists():
        np.save(path,features(raw))
    feat = np.load(path)
    assert np.isfinite(feat).all() and feat.shape[:2]==(len(raw),len(raw))
    log.add('retrieval_features',shape=feat.shape,sha256=digest(path))
    splits = t1_splits(train)
    splits['test'] = np.arange(len(train)),np.arange(len(train),len(raw))
    for f,(fit,valid) in splits.items():
        log.add('fit',model='Phrase retrieval',track='T1',split=f,pairs=len(fit)*(len(fit)-1),trees=90,seed=42)
        preds,scores = train_predict(feat,train,fit,valid)
        file = OUT/f'{f}_retrieval.json'
        file.write_text(json.dumps(preds,ensure_ascii=False))
        np.savez(OUT/f'{f}_retrieval.npz',scores=scores,fit=fit,valid=valid)
        log.add('trained',model='Phrase retrieval',track='T1',split=f,sha256=digest(file))
        if f!='test':
            evaluate_t1('Phrase retrieval',f,preds,train.iloc[valid].phrase.tolist())


if __name__=='__main__':
    with stage('retrieval',__file__):
        main()
