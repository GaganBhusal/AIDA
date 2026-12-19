"""Fit the winning translation recipe from scratch on each translation-signer partition."""
import numpy as np
import torch
from sign_lab import OUT,stage,log,dataset,evaluate_t1
from sign_translate import train_one
from sign_rerank import likelihood
from sign_retrieve import train_predict


def run():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train,_,raw = dataset('T1')
    rec,_,x2 = dataset('T2')
    raw = torch.from_numpy(raw)
    x = raw.to(device)
    x2 = torch.from_numpy(x2[:len(rec)]).to(device)
    groups = sorted(train.groupby('participant_id').indices.values(),key=len,reverse=True)
    cases = [g for g in groups if len(g)>=10]+[np.concatenate([g for g in groups if len(g)<10])]
    refs,outputs,control = [],[],[]
    basic = np.load(OUT/'phrase_distances.npy',mmap_mode='r')
    folder = OUT/'translators'
    for i,valid in enumerate(cases):
        fit = np.setdiff1d(np.arange(len(train)),valid)
        f = 'group'+str(i)
        assert set(train.iloc[fit].participant_id).isdisjoint(train.iloc[valid].participant_id)
        gt = train.iloc[valid].phrase.tolist()
        bank = train.iloc[fit].phrase.to_numpy()
        log.add('fit',model='Group retrieval replay',track='T1',split=f,seed=42)
        _,base = train_predict(basic,train,fit,valid)
        log.add('trained',model='Group retrieval replay',track='T1',split=f)
        scores = [base]
        for key in ('SegmentTFIDF','SegmentOverlap','AnatomyOverlap'):
            blob = np.load(OUT/f'{f}_{key}.npz')
            assert np.array_equal(blob['fit'],fit) and np.array_equal(blob['valid'],valid)
            scores.append(blob['scores'])
        ranks = [np.argsort(np.argsort(v,axis=1),axis=1) for v in scores]
        fusion = sum(np.exp((r-len(fit)+1)/4.) for r in ranks)
        indices = np.argsort(-fusion,axis=1)[:,:12]
        base_scores = np.take_along_axis(fusion,indices,axis=1)
        energies = []
        for name in ('gru_base','gru_concepts','tcn_concepts'):
            preds = train_one(train,x,rec,x2,fit,valid,f,name,600,42,device)
            evaluate_t1(name+' s42',f,preds,gt)
            if name=='gru_base':
                control.extend(preds)
            energies.append(likelihood(folder,f'{f}_{name}_42',raw,fit,valid,bank,indices))
        def scale(a):
            return (a-a.mean(1,keepdims=True))/a.std(1,keepdims=True).clip(.001)
        ranked = scale(base_scores)+.55*scale(np.mean(energies,axis=0))
        pred = bank[indices[np.arange(len(valid)),ranked.argmax(1)]].tolist()
        evaluate_t1('DecoderRank',f,pred,gt)
        refs.extend(gt)
        outputs.extend(pred)
    assert len(refs)==len(train)
    evaluate_t1('DecoderRank','group_pooled',outputs,refs)
    evaluate_t1('gru_base s42','group_pooled',control,refs)


if __name__=='__main__':
    with stage('group_decoder',__file__):
        run()
