"""Evaluate both free generation and a fixed retrieval shortlist under each dedicated encoder."""
import argparse
import json
import traceback
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from aida_nsl.training.metrics import compute_track1_metrics
from stream_data import OUT,OLD,DATA,LOG,norm,tables,digest
from stream_model import SentenceModel,valid_mask


def scale(x):
    return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(.00001)


@torch.inference_mode()
def likelihood(ck,bank,valid,raw,lengths,choices):
    model = SentenceModel(len(ck['words']))
    model.load_state_dict(ck['model'])
    model.eval()
    table = {word:i for i,word in enumerate(ck['words'])}
    rows = [torch.tensor([1]+[table[w] for w in norm(s).split()]+[2]) for s in bank]
    y = torch.nn.utils.rnn.pad_sequence(rows,batch_first=True)
    x = ((raw[valid]-ck['mean'])/ck['sd']).clamp(-5,5)
    n = lengths[valid]
    x = x*valid_mask(n,x.size(1))[:,:,None]
    z,mask,h = model.encode(x,n)
    vals = []
    for indices in choices.T:
        chosen = y[indices]
        scores,_ = model.decode(z,mask,h,chosen[:,:-1])
        gold = chosen[:,1:]
        ce = F.cross_entropy(scores.transpose(1,2),gold,reduction='none',ignore_index=0)
        vals.append((-ce.sum(1)/(gold!=0).sum(1)).numpy())
    return np.stack(vals,axis=1)


def evaluate(f,model,values,bank,indices,refs,seed):
    pred = bank[indices[np.arange(len(indices)),values.argmax(1)]].tolist()
    file = OUT/f'{f}_rank_{model}_s{seed}.json'
    file.write_text(json.dumps(pred,ensure_ascii=False))
    LOG.add('rank_predictions',model=model,split=f,seed=seed,unique=len(set(pred)),
            max_repeat=max(Counter(pred).values()),sha256=digest(file))
    if refs is not None:
        metrics = compute_track1_metrics(pred,refs,data_dir=DATA)
        LOG.add('score',family='reranked',track='T1',model=model,split=f,seed=seed,
                score=metrics['t1_score'],metrics=metrics)


def run():
    a,b,frame,folds,_ = tables()
    data = np.load(OUT/'streams.npz')
    assert np.array_equal(data['ids'],frame.sequence_id.to_numpy(dtype=str))
    raw = torch.from_numpy(data['x'])
    lengths = torch.from_numpy(data['lengths'])
    for f,(fit,valid) in folds.items():
        path = OUT/f'{f}_shortlist.npz'
        if not path.exists():
            continue
        blob = np.load(path)
        assert np.array_equal(fit,blob['fit']) and np.array_equal(valid,blob['valid'])
        bank = a.iloc[fit].phrase.to_numpy()
        refs = None if f=='test' else a.iloc[valid].phrase.tolist()
        elastic = blob['elastic']
        indices = np.argsort(-elastic,axis=1)[:,:12]
        base = scale(np.take_along_axis(elastic,indices,axis=1))
        for seed in (42,137,2026):
            scores = {}
            for path in sorted(OUT.glob(f'{f}_*_s{seed}.pt')):
                key = path.stem[len(f)+1:-len(f'_s{seed}')]
                if not path.with_suffix('.json').exists():
                    continue
                cache = path.with_suffix('.nll.npz')
                if cache.exists():
                    stored = np.load(cache)
                    assert np.array_equal(stored['indices'],indices)
                    scores[key] = stored['values']
                    continue
                ck = torch.load(path,map_location='cpu',weights_only=False)
                assert np.array_equal(ck['fit'],fit) and np.array_equal(ck['valid'],valid)
                assert ck['arm']==key and ck['seed']==seed
                vals = likelihood(ck,bank,valid,raw,lengths,indices)
                assert np.isfinite(vals).all()
                scores[key] = vals
                evaluate(f,key,base+.55*scale(vals),bank,indices,refs,seed)
                np.savez(cache,values=vals,indices=indices)
            for tag,arms in [('restricted',['shared','mask']),('unrestricted',['all','all_mask']),
                             ('consensus',['shared','mask','all','all_mask'])]:
                if set(arms)<=scores.keys():
                    predfile = OUT/f'{f}_rank_{tag}_s{seed}.json'
                    if not predfile.exists():
                        avg = np.mean([scores[k] for k in arms],axis=0)
                        evaluate(f,tag,base+.55*scale(avg),bank,indices,refs,seed)


if __name__=='__main__':
    LOG.add('start',stage='decode',code=digest(__file__))
    try:
        run()
        LOG.add('finish',stage='decode')
    except BaseException:
        LOG.add('failure',stage='decode',error=traceback.format_exc())
        raise
