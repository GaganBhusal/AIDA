"""Match signs under variation in speed, hand orientation and location."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

from finals_alignment import DATA, DEST, FINALS, extract, load_aida_tables, make_cv_splits
from score_finals_alignment import relative, evaluate, load_official_metric_module


def streams_for(path):
    p, s = extract(path, temporal=True)
    # Use hand articulation in a palm-local frame to complement global orientation.
    streams = [s[i] for i in (0, 2, 3, 4, 6, 7, 8, 9, 12, 13, 16, 17, 18, 22)]
    def norm(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), .001)
    for start in (21, 0):
        hand = p[:, start:start+21] - p[:, start:start+1]
        hand[:, :, 2] *= .65
        size = np.linalg.norm(hand[:, 9], axis=-1, keepdims=True)
        forward = norm(hand[:, 9])
        normal = norm(np.cross(forward, hand[:, 5]-hand[:, 17]))
        side = np.cross(normal, forward)
        local = hand @ np.stack([forward, side, normal], axis=-1)
        streams.append((local[:, 1:] / np.maximum(size[:,None], .04)).reshape(len(p), -1))
        streams.append(np.concatenate([forward, normal], axis=-1))
    # Opening, width and contour of lips, normalized by outer eye separation.
    eyes = np.linalg.norm(p[:,64,:2]-p[:,65,:2],axis=-1,keepdims=True)
    lip = p[:,42:62,:2]
    lip = (lip-lip.mean(1,keepdims=True))/np.maximum(eyes[:,None],.08)
    streams.append(lip.reshape(len(p),-1))
    streams.append(lip.reshape(len(p),-1)-lip.reshape(len(p),-1).mean(0))
    streams.append(np.diff(s[2],axis=0,prepend=s[2][:1]))
    streams.append(np.diff(s[6],axis=0,prepend=s[6][:1]))
    return [np.clip(a,-4,4).reshape(10,2,-1).mean(axis=1).astype('f') for a in streams]


def cost_grid(a, b):
    # All pairs in a small query block against the training reference library.
    n, t, d = a.shape
    x, y = a.reshape(-1,d), b.reshape(-1,d)
    dist = (x*x).sum(1)[:,None] + (y*y).sum(1)[None,:] - 2 * (x @ y.T)
    dist = np.sqrt(np.maximum(0,dist)).reshape(n,t,len(b),t).transpose(1,3,0,2).copy()
    dp = np.full((t+1,t+1,n,len(b)), np.inf, dtype='f')
    dp[0,0] = 0
    for i in range(t):
        for j in range(max(0,i-3),min(t,i+4)):
            v = dist[i,j]
            dp[i+1,j+1] = v + np.minimum(dp[i,j]+v,np.minimum(dp[i+1,j],dp[i,j+1]))
    aligned = dp[-1,-1]/(2*t)
    common = (dist.min(0).mean(0)+dist.min(1).mean(0))*.5
    return aligned, common


def build(frame, train):
    q = np.r_[np.flatnonzero(train.label_id.duplicated(keep=False)),np.arange(len(train),len(frame))]
    cache = DEST/'temporal.npz'
    ids = frame.sequence_id.to_numpy(dtype=str)
    if cache.exists():
        archive = np.load(cache)
        assert np.array_equal(archive['ids'],ids) and np.array_equal(archive['q'],q)
        return q,archive['values']
    groups = list(zip(*(streams_for(path) for path in frame.path)))
    x = np.empty((len(q),len(train),len(groups)*3),dtype='f')
    for k, group in enumerate(groups):
        bank = np.stack(group)
        for j in range(0,len(q),16):
            idx = q[j:j+16]
            a,b = cost_grid(bank[idx],bank[:len(train)])
            x[j:j+16,:,3*k] = a
            x[j:j+16,:,3*k+1] = b
        speed = np.diff(bank,axis=1)
        movement = np.concatenate([bank.std(1),np.abs(speed).mean(1),bank[:,-2:].mean(1)-bank[:,:2].mean(1)],axis=1)
        x[:,:,3*k+2] = cdist(movement[q],movement[:len(train)])
        print('Measured stream',k+1,'/',len(groups),flush=True)
    assert np.isfinite(x).all()
    np.savez(cache,ids=ids,q=q,values=x)
    return q,x


def train_ranker(x, q, fit, valid, labels):
    bank = labels[fit]
    repeated = np.flatnonzero(np.bincount(bank)[bank] > 1)
    query = np.r_[fit[repeated],valid]
    loc = np.searchsorted(q,query)
    assert (q[loc]==query).all() and not set(fit).intersection(valid)
    n = len(repeated)
    self_pair = (np.arange(n),repeated)
    target = bank[repeated,None]==bank[None,:]
    target[self_pair] = False
    z = x[loc[:,None],fit[None,:]]
    z[self_pair] = np.inf
    for k in range(z.shape[-1]):
        d = z[:,:,k]
        scale = np.partition(d,20,axis=1)[:,20:21]
        floor = max(.00001,.15*np.median(d[:n]))
        d[:] = np.log1p(np.minimum(d/np.maximum(scale,floor),12))
    # Penalize exemplars that match many unrelated training signs.
    density = np.partition(z[:n],6,axis=0)[:6].mean(0)
    def objective(w):
        s = -(z[:n] @ w.astype('f'))
        s[self_pair] = -np.inf
        positive = np.where(target,s,-np.inf)
        total = logsumexp(s,axis=1,keepdims=True)
        match = logsumexp(positive,axis=1,keepdims=True)
        g = (np.exp(positive-match)-np.exp(s-total)).ravel()
        delta = w-.45
        grad = g @ z[:n].reshape(-1,len(w)) / n
        return float(np.mean(total-match)+.025*(delta@delta)), grad+.05*delta
    model = minimize(objective,np.full(z.shape[-1],.45),jac=True,method='L-BFGS-B',bounds=[(0,8)]*z.shape[-1])
    assert np.isfinite(model.fun) and target.any(axis=1).all()
    scores = -(z[n:] @ model.x.astype('f'))
    correction = density @ model.x.astype('f')
    def reduce(s):
        result = np.full((len(valid),int(bank.max())+1),-np.inf)
        for i,label in enumerate(bank):
            result[:,label] = np.maximum(result[:,label],s[:,i])
        assert np.isfinite(result).all()
        return relative(result)
    return reduce(scores),reduce(scores+.4*correction)


def save_candidate(values,frame,test,valid,mapping,filename):
    source = pd.read_csv(FINALS/'motion_match/submission_bilstm_fourth.csv',keep_default_na=False)
    assert source[['sequence_id','task_type']].equals(test[['sequence_id','task_type']])
    mask = source.task_type=='recognition'
    assert frame.iloc[valid].sequence_id.tolist()==source[mask].sequence_id.tolist()
    inverse = {v:k for k,v in mapping.items()}
    result = source.copy()
    result.loc[mask,'prediction'] = [inverse[i] for i in values.argmax(axis=1)]
    assert result[~mask].equals(source[~mask]) and result.loc[mask,'prediction'].isin(mapping).all()
    assert result.prediction.str.strip().ne('').all() and result.sequence_id.is_unique
    load_official_metric_module(DATA)._align(source,result,'sequence_id')
    path = DEST/filename
    result.to_csv(path,index=False)
    assert pd.read_csv(path,keep_default_na=False).equals(result)
    print('Saved',path,'changes',int((source.prediction!=result.prediction).sum()),flush=True)


def main():
    _,train,test,mapping = load_aida_tables(DATA)
    frame = pd.concat([train,test[test.task_type=='recognition']],ignore_index=True)
    q,x = build(frame,train)
    results = {}
    splits = make_cv_splits(train,n_folds=5,strategy='multishot_cv',seed=42)
    for name in ['fold0','fold1','retro','fold2','fold3','fold4','test']:
        have_neural = name in ('fold0','fold1','retro','test')
        if have_neural:
            split = np.load(DEST/f'{name}.npz')
            fit,valid = split['fit'],split['valid']
        else:
            fit,valid = splits[int(name[-1])]
        temporal, calibrated = train_ranker(x,q,fit,valid,train.label_id.to_numpy())
        methods = dict(temporal=temporal,calibrated=calibrated)
        if have_neural:
            neural = relative(np.log(np.maximum(split['probs'],1e-20)))
            anatomy = relative(np.load(DEST/f'{name}_scores.npy'))
            methods.update(hybrid=temporal+neural,balanced=calibrated+neural,
                           consensus=temporal+anatomy+neural)
        np.savez(DEST/f'{name}_temporal.npz',**methods)
        if name!='test':
            results[name] = evaluate(name,methods,frame,valid,mapping)
            (DEST/'temporal_validation.json').write_text(json.dumps(results,indent=2))
    choice = max(methods,key=lambda k:sum(results[f][k]['score'] for f in ('fold0','fold1')))
    print('Selected',choice)
    save_candidate(methods[choice],frame,test,valid,mapping,'submission_temporal.csv')


if __name__ == '__main__':
    main()
