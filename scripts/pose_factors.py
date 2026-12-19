"""Separate camera orientation from random landmark noise and local tracking gaps."""
import numpy as np
import torch
from pose_raw import OUT, BASE, FOLDS, DATA, LOG, save, suite, tables, digest
from pose_views import encode, level, simulate
from pose_eval import predict
from deep_text import DEV, path_decode, norm
from aida_nsl.training.metrics import compute_track1_metrics
from transfer_data import metrics


class QueryView:
    def __init__(self,values,ids):
        self.ids = ids
        self.values = torch.tensor(values,device=DEV)

    def __getitem__(self,index):
        rows,*rest = index if isinstance(index,tuple) else (index,)
        local = np.searchsorted(self.ids,rows)
        assert np.array_equal(self.ids[local],rows)
        return self.values[(local,*rest)]


def conditions(x,j):
    rng = np.random.default_rng(751000+j)
    rotated = simulate(x,731000+j,jitter=0)
    more = simulate(x,731000+j,jitter=.012)
    noise = x+rng.normal(0,.008,x.shape).astype('f')
    missing = simulate(x,741000+j,jitter=.008)
    start = rng.integers(len(x)//4,max(len(x)//4+1,len(x)*3//4))
    missing[start:start+max(6,int(.14*len(x))),:42] = np.nan
    return dict(tilt=rotated, tilt_fixed=level(rotated), noise=noise,
                noisy_tilt=more, noisy_fixed=level(more), dropout=missing, dropout_fixed=level(missing))


def run(task):
    meta = tables() if task=='T1' else suite()
    splits = meta[3] if task=='T1' else meta.splits
    folds = FOLDS[2:]+['retro']
    ids = np.unique(np.concatenate([splits[f][1] for f in folds]))
    ref = np.load(BASE/f'{task}_motion.npz')
    raw = np.load(OUT/f'{task}_raw.npz')
    x,idx = raw['x'],raw['offsets']
    if task=='T1':
        inputs = {'clean':torch.tensor(ref['x'],device=DEV)}
    else:
        inputs = {'clean':torch.tensor(np.stack([ref[k][:,:,:288] for k in ('x','motion')],1),device=DEV)}
    variants = {}
    n = 96 if task=='T1' else 48
    for r,j in enumerate(ids):
        for k,v in conditions(x[idx[j]:idx[j+1]],int(j)).items():
            pair = encode(v,n,'level')
            feat = pair[0] if task=='T1' else np.stack(pair[:2])[:,:,:288]
            if k not in variants:
                variants[k] = np.empty((len(ids),*feat.shape),dtype='f')
            variants[k][r] = feat
    for k,v in variants.items():
        # Only the specified held-out query rows are read from these arrays.
        inputs[k] = QueryView(v,ids)
    del x,variants
    results = {}
    for f in folds:
        fit,val = splits[f]
        assert np.isin(val,ids).all()
        d = predict(task,f,'old',943,inputs,meta)
        stats = {}
        store = {}
        for k in inputs:
            if task=='T1':
                phrases = [norm(p).split() for p in meta[0].iloc[fit].phrase]
                counts = np.rint(d['estimate']).astype(int)
                ix = np.arange(len(val)),counts-2
                pred = path_decode(d[k+'_token'][ix],d[k+'_logits'][ix],d['words'],counts,phrases)
                score = compute_track1_metrics(pred,meta[0].iloc[val].phrase.tolist(),data_dir=DATA)['t1_score']
                if k=='clean':
                    assert pred==np.load(BASE/f'T_{f}_adaptive_943.npz')['pred'].tolist()
                store[k] = pred
            else:
                score = metrics(meta,val,d[k])['score']
                store[k] = d[k].argmax(1)
            stats[k] = float(score)
        dest = OUT/f'{task}_{f}_factors.npz'
        np.savez(dest,val=val,**store)
        LOG.add('factors',track=task,split=f,results=stats,sha256=digest(dest),source=digest(__file__))
        results[f] = stats
    results['later'] = {k:float(np.mean([results[f][k] for f in FOLDS[2:]])) for k in inputs}
    print(task,results['later'],flush=True)
    save(task+'_factors.json',results)


if __name__=='__main__':
    for task in ('T1','T2'):
        run(task)
