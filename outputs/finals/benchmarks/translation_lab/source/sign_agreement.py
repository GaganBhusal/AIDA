"""Require independent support from the query-normalized model for a retrieved phrase."""
import json
from collections import Counter
import numpy as np
import torch
from sign_lab import OUT,ALL,dataset,log,stage,evaluate_t1,digest
from sign_rerank import likelihood
from sign_retrieve import train_predict


def run():
    train,_,raw = dataset('T1')
    raw = torch.from_numpy(raw)
    refs,combined = [],[]
    for f in ALL+['test']+[f'group{i}' for i in range(5)]:
        blob = np.load(OUT/f'{f}_relative.npz')
        fit,valid = blob['fit'],blob['valid']
        assert set(fit).isdisjoint(valid)
        bank = train.iloc[fit].phrase.to_numpy()
        if f.startswith('group'):
            log.add('fit',track='T1',model='Agreement retrieval replay',split=f,seed=42)
            _,base = train_predict(np.load(OUT/'phrase_distances.npy',mmap_mode='r'),train,fit,valid)
            log.add('trained',track='T1',model='Agreement retrieval replay',split=f)
            raw_scores = [base]+[np.load(OUT/f'{f}_{k}.npz')['scores'] for k in ('SegmentTFIDF','SegmentOverlap','AnatomyOverlap')]
            ranks = [np.argsort(np.argsort(v,axis=1),axis=1) for v in raw_scores]
            fusion = sum(np.exp((r-len(fit)+1)/4.) for r in ranks)
            indices = np.argsort(-fusion,axis=1)[:,:12]
            m = np.take_along_axis(fusion,indices,axis=1)
            conditional = np.mean([likelihood(OUT/'translators',f'{f}_{k}_42',raw,fit,valid,bank,indices)
                                   for k in ('gru_base','gru_concepts','tcn_concepts')],axis=0)
            def scale(a):
                return (a-a.mean(1,keepdims=True))/a.std(1,keepdims=True).clip(.001)
            rank = scale(m)+.55*scale(conditional)
            first = bank[indices[np.arange(len(indices)),rank.argmax(1)]].tolist()
        else:
            first = json.loads((OUT/f'{f}_DecoderRank.json').read_text())
        alternative = json.loads((OUT/f'{f}_RelativeDecoder.json').read_text())
        top = bank[np.argsort(-blob['scores'],axis=1)[:,:5]]
        pred = [a if a in candidates else b for a,b,candidates in zip(first,alternative,top)]
        dest = OUT/f'{f}_Agreement.json'
        dest.write_text(json.dumps(pred,ensure_ascii=False))
        log.add('predictions',model='Agreement',split=f,track='T1',sha256=digest(dest),
                unique=len(set(pred)),most_frequent=max(Counter(pred).values()),changed=sum(a!=b for a,b in zip(first,pred)))
        if f!='test':
            truth = train.iloc[valid].phrase.tolist()
            evaluate_t1('Agreement',f,pred,truth)
            if f.startswith('group'):
                refs.extend(truth)
                combined.extend(pred)
    evaluate_t1('Agreement','group_pooled',combined,refs)


if __name__=='__main__':
    with stage('agreement',__file__):
        run()
