"""Train a query-normalized sentence matcher to reduce sensitivity to absolute distances."""
from collections import Counter
import json
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sign_lab import DATA,OUT,stage,log,t1_splits,dataset,evaluate_t1,digest,load_official_metric_module
from sign_segments import targets,language_overlap
from sign_rerank import likelihood


def normalize(features,fit,valid):
    # Calibrate against the training library separately per query and cue.
    # Exclude exact self-comparisons from moments when fitting the model.
    query = np.r_[fit,valid]
    x = features[query[:,None],fit]
    n = len(fit)
    self_idx = (np.arange(n),np.arange(n))
    x[self_idx] = 0
    denom = np.full((len(x),1,x.shape[2]),n,dtype='f')
    denom[:n] -= 1
    mean = x.sum(1,keepdims=True)/denom
    sd = np.sqrt(np.maximum(0,(x*x).sum(1,keepdims=True)/denom-mean**2))
    return ((x-mean)/np.maximum(sd,.0001)).clip(-5,5)


def run():
    train,test,raw = dataset('T1')
    metric = load_official_metric_module(DATA)
    raw = torch.from_numpy(raw)
    splits = t1_splits(train)
    groups = sorted(train.groupby('participant_id').indices.values(),key=len,reverse=True)
    cases = [g for g in groups if len(g)>=10]+[np.concatenate([g for g in groups if len(g)<10])]
    for i,v in enumerate(cases):
        splits['group'+str(i)] = np.setdiff1d(np.arange(len(train)),v),v
    splits['test'] = np.arange(len(train)),np.arange(len(train),len(raw))
    cache = {}
    all_preds = {}
    refs = []
    basic = np.load(OUT/'phrase_distances.npy',mmap_mode='r')
    for f,(fit,valid) in splits.items():
        prefix = 'retro' if f=='retro' else 'test'
        local = np.load(OUT/f'{prefix}_local_signs.npy',mmap_mode='r')
        # Drop symmetric duplicates and use both shared and independently calibrated channels.
        sel = np.r_[tuple(np.arange(i,i+14) for i in range(0,local.shape[-1],28))]
        x = np.concatenate([normalize(basic,fit,valid),normalize(local[:,:,sel],fit,valid)],axis=2)
        bank = train.iloc[fit].phrase.to_numpy()
        overlap = language_overlap(train,fit,metric,cache)
        target = .55*overlap + .45*targets(bank)
        n = len(fit)
        a,b = np.where(~np.eye(n,dtype=bool))
        y = target[a,b]
        model = HistGradientBoostingRegressor(max_iter=115,max_leaf_nodes=10,min_samples_leaf=32,
                       learning_rate=.065,l2_regularization=2.,early_stopping=False,random_state=42)
        log.add('fit',track='T1',model='RelativeMatch',split=f,pairs=len(y),features=x.shape[-1],trees=115,seed=42)
        model.fit(x[a,b],y,sample_weight=1+6*y)
        scores = model.predict(x[n:].reshape(-1,x.shape[-1])).reshape(len(valid),n)
        np.savez(OUT/f'{f}_relative.npz',fit=fit,valid=valid,scores=scores)
        log.add('trained',track='T1',model='RelativeMatch',split=f)
        def scaled(v):
            return (v-v.mean(1,keepdims=True))/np.maximum(v.std(1,keepdims=True),1e-5)
        rel = scaled(scores)
        original = [np.load(OUT/f'{f}_{m}.npz')['scores'] for m in ('SegmentTFIDF','SegmentOverlap','AnatomyOverlap')]
        combined = rel+np.mean([scaled(v) for v in original],axis=0)
        # Combine direct and relative scores, or rely solely on normalized motion.
        options = {}
        for label,values in [('Relative',rel),('Mixed',combined)]:
            ids = (-values).argsort(1)[:,:12]
            base = np.take_along_axis(values,ids,axis=1)
            cond = np.mean([likelihood(OUT/'translators',f'{f}_{arch}_42',raw,fit,valid,bank,ids)
                            for arch in ('gru_base','gru_concepts','tcn_concepts')],axis=0)
            choices = scaled(base)+.55*scaled(cond)
            options[label] = bank[ids[:,0]].tolist()
            options[label+'Decoder'] = bank[ids[np.arange(len(ids)),choices.argmax(1)]].tolist()
        if f.startswith('group'):
            refs.extend(train.iloc[valid].phrase.tolist())
        for name,words in options.items():
            path = OUT/f'{f}_{name}.json'
            path.write_text(json.dumps(words,ensure_ascii=False))
            log.add('predictions',model=name,split=f,track='T1',sha256=digest(path),
                    unique=len(set(words)),most_frequent=max(Counter(words).values()))
            if f.startswith('group'):
                all_preds.setdefault(name,[]).extend(words)
            if f!='test':
                evaluate_t1(name,f,words,train.iloc[valid].phrase.tolist())
    for name,words in all_preds.items():
        evaluate_t1(name,'group_pooled',words,refs)


if __name__=='__main__':
    with stage('normalized_matching',__file__):
        run()
