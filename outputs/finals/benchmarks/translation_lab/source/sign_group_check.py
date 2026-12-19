"""Stress-test phrase retrieval on held-out translation signers. IDs are only split keys."""
import json
import numpy as np
from scipy.spatial.distance import cdist

from sign_lab import OUT,log,stage,dataset,DATA,load_official_metric_module,evaluate_t1
from sign_retrieve import train_predict
from sign_segments import score_pairs,targets,language_overlap


def main():
    train,_,raw = dataset('T1')
    metric = load_official_metric_module(DATA)
    basic = np.load(OUT/'phrase_distances.npy',mmap_mode='r')
    full = np.concatenate([basic,np.load(OUT/'test_local_signs.npy',mmap_mode='r')],axis=-1)
    cache = {}
    groups = sorted(train.groupby('participant_id').indices.values(),key=len,reverse=True)
    # Include every signer, pooling tiny groups into one fold. Report the severe
    # low-data case (88 remaining examples) separately from other signer splits.
    cases = [g for g in groups if len(g)>=10]
    cases.append(np.concatenate([g for g in groups if len(g)<10]))
    refs,preds = [],{}
    for i,valid in enumerate(cases):
        fit = np.setdiff1d(np.arange(len(train)),valid)
        f = 'group'+str(i)
        assert set(train.iloc[fit].participant_id).isdisjoint(train.iloc[valid].participant_id)
        log.add('split',track='T1',split=f,n_train=len(fit),n_valid=len(valid),criterion='translation signer disjoint')
        bank = train.iloc[fit].phrase.to_numpy()
        lex,overlap = targets(bank), language_overlap(train,fit,metric,cache)
        log.add('fit',model='Phrase retrieval',track='T1',split=f,pairs=len(fit)*(len(fit)-1),trees=90)
        _,base = train_predict(basic,train,fit,valid)
        log.add('trained',model='Phrase retrieval',track='T1',split=f)
        a = score_pairs(full,fit,valid,lex,'SegmentTFIDF',f)
        b = score_pairs(full,fit,valid,overlap,'SegmentOverlap',f)
        c = score_pairs(basic,fit,valid,overlap,'AnatomyOverlap',f)
        ranks = [np.argsort(np.argsort(v,axis=1),axis=1) for v in (base,a,b,c)]
        fused = sum(np.exp((r-len(fit)+1)/4.) for r in ranks)
        gt = train.iloc[valid].phrase.tolist()
        refs.extend(gt)
        for name,values in [('Phrase retrieval',base),('SegmentTFIDF',a),('SegmentOverlap',b),('AnatomyOverlap',c),('RankFusion',fused)]:
            labels = bank[values.argmax(1)].tolist()
            preds.setdefault(name,[]).extend(labels)
            evaluate_t1(name,f,labels,gt)
    assert len(refs)==len(train)
    for name,words in preds.items():
        evaluate_t1(name,'group_pooled',words,refs)


if __name__=='__main__':
    with stage('group_stress',__file__):
        main()
