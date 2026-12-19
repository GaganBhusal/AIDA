"""Retrieve a shortlist from training sentences without any recognition-network weights."""
import json
import traceback
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from aida_nsl.training.metrics import compute_track1_metrics,load_official_metric_module
from sign_segments import language_overlap,targets
from sign_relative import normalize
from stream_data import DATA,OUT,OLD,LOG,tables,digest


def motion_pairs(x):
    # Ordered and order-free costs for short windows, and a banded alignment.
    n,t,c = x.shape
    a = x.reshape(-1,c)
    s = (a*a).sum(1)
    D = np.sqrt(np.maximum(s[:,None]+s[None,:]-2*(a@a.T),0)/c)
    D = D.reshape(n,t,n,t).transpose(0,2,1,3)
    hit = D.min(-1)
    diagonal = D.diagonal(axis1=2,axis2=3)
    best = np.partition(hit,3,axis=-1)[:,:,:4].mean(-1)
    parts = [diagonal.mean(2),diagonal.std(2),hit.mean(2),hit.mean(2).T,best,best.T]
    for j in (0,4,8,12):
        segment = D[:,:,j:j+4,j:j+4]
        parts.extend([segment.min(-1).mean(-1),segment.min(-2).mean(-1)])
    # Rolling buffers keep the full clip-by-clip comparison within laptop RAM.
    prev = np.full((t+1,n,n),np.inf,dtype='f')
    prev[0] = 0
    for i in range(t):
        new = np.full_like(prev,np.inf)
        for j in range(max(i-4,0),min(t,i+5)):
            v = D[:,:,i,j]
            new[j+1] = v+np.minimum(prev[j]+v,np.minimum(prev[j+1],new[j]))
        prev = new
    return np.stack(parts+[prev[-1]/(2*t)],axis=2)


def features(a,frame):
    # The only earlier input reused is plain landmark geometry, not model predictions.
    old = np.load(OLD/'T1_inputs.npz')
    sub = frame[frame.task_type=='translation'] if 'task_type' in frame else None
    assert np.array_equal(old['ids'],np.r_[a.sequence_id.to_numpy(dtype=str),sub.sequence_id.to_numpy(dtype=str)])
    basic = np.load(OLD/'phrase_distances.npy',mmap_mode='r')
    file = OUT/'elastic.npy'
    if not file.exists():
        raw = np.load(OUT/'streams.npz')
        assert np.array_equal(raw['ids'],frame.sequence_id.to_numpy(dtype=str))
        use = np.r_[np.arange(len(a)),np.arange(len(frame)-len(sub),len(frame))]
        n = raw['lengths'][use]
        x = raw['x'][use]
        parts = []
        for row,l in zip(x,n):
            parts.append(np.stack([part.mean(0) for part in np.array_split(row[:l],16)]))
        x = np.stack(parts)
        z = np.diff(x,axis=1,prepend=x[:,:1])
        blocks = [x[:,:,:60],x[:,:,60:120],x[:,:,120:128],x[:,:,128:138],x[:,:,138:],
                  z[:,:,:120],z[:,:,120:138],x[:,:,120:124]-x[:,:,120:124].mean(1,keepdims=True)]
        sections = [motion_pairs(block) for block in blocks]
        np.save(file,np.concatenate(sections,axis=2))
        LOG.add('features',kind='elastic',sha256=digest(file),blocks=len(blocks))
    return np.concatenate([basic,np.load(file)],axis=2)


def run():
    a,b,frame,folds,former = tables()
    X = features(a,frame)
    metric = load_official_metric_module(DATA)
    cache = {}
    for f,(fit,valid) in folds.items():
        dest = OUT/f'{f}_shortlist.npz'
        if dest.exists():
            continue
        # Pair arrays use T1-only numbering. Test clips follow the training library.
        val = np.arange(len(a),len(X)) if f=='test' else valid
        bank = a.iloc[fit].phrase.to_numpy()
        ca,cb = np.where(~np.eye(len(fit),dtype=bool))
        overlap = language_overlap(a,fit,metric,cache)
        y = (.55*overlap+.45*targets(bank))[ca,cb]
        adjusted = normalize(X,fit,val)
        variants = {}
        for mode in ['absolute','normalized']:
            features_in = adjusted if mode=='normalized' else X[np.r_[fit,val][:,None],fit]
            model = HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=10,min_samples_leaf=30,
                  learning_rate=.07,l2_regularization=2.,early_stopping=False,random_state=42)
            LOG.add('fit_ranker',model=mode,split=f,pairs=len(ca),features=X.shape[-1],seed=42)
            model.fit(features_in[ca,cb],y,sample_weight=1+6*y)
            vals = model.predict(features_in[len(fit):].reshape(-1,X.shape[2])).reshape(len(val),-1)
            variants[mode] = vals
        def scale(z):
            return (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True).clip(.00001)
        variants['elastic'] = .35*scale(variants['absolute'])+.65*scale(variants['normalized'])
        np.savez(dest,fit=fit,valid=valid,**variants)
        LOG.add('shortlist',split=f,sha256=digest(dest))
        for k,z in variants.items():
            pred = bank[z.argmax(1)].tolist()
            if f!='test':
                metrics = compute_track1_metrics(pred,a.iloc[valid].phrase.tolist(),data_dir=DATA)
                LOG.add('score',family='retrieval',model=k,split=f,score=metrics['t1_score'],metrics=metrics)


if __name__=='__main__':
    LOG.add('start',stage='search',code=digest(__file__))
    try:
        run()
        LOG.add('finish',stage='search')
    except BaseException:
        LOG.add('failure',stage='search',error=traceback.format_exc())
        raise
