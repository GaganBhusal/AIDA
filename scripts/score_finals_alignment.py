"""Train a regularized retrieval model. Use only bank examples for all learned distances."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

from finals_alignment import DATA, DEST, FINALS, load_aida_tables, compute_track2_metrics
from aida_nsl.training.metrics import load_official_metric_module


def relative(score):
    top = score.max(axis=1,keepdims=True)
    tenth = np.partition(score,-10,axis=1)[:,-10:-9]
    return (score-top)/np.maximum(1e-6,top-tenth)


def fit_distance(features, dims, fit, valid, labels):
    bank = labels[fit]
    repeated = np.flatnonzero(np.bincount(bank)[bank] > 1)
    rows = np.r_[fit[repeated],valid]
    target = bank[repeated,None] == bank[None,:]
    exclude = (np.arange(len(repeated)),repeated)
    target[exclude] = False
    X = np.empty((len(rows),len(bank),len(dims)),dtype=np.float32)
    for k, block in enumerate(np.split(features, np.cumsum(dims)[:-1],axis=1)):
        d = cdist(block[rows], block[fit], 'euclidean').astype('float32')
        d[exclude] = np.inf
        # Soft floor keeps a missing hand from overwhelming the rest of a comparison.
        reference = np.partition(d, 25, axis=1)[:,25:26]
        floor = max(1e-5, 0.15*np.median(d[:len(repeated)]))
        X[:,:,k] = np.log1p(np.minimum(d / np.maximum(reference,floor), 12))
    x = X[:len(repeated)]
    def loss(w):
        score = -(x @ w.astype(np.float32))
        score[exclude] = -np.inf
        positive = np.where(target,score,-np.inf)
        all_z = logsumexp(score,axis=1,keepdims=True)
        pos_z = logsumexp(positive,axis=1,keepdims=True)
        grad = np.exp(positive-pos_z) - np.exp(score-all_z)
        penalty = w-0.4
        derivative = np.einsum('ij,ijk->k',grad,x,optimize=True)/len(repeated)
        return float(np.mean(all_z-pos_z)+0.025*np.sum(penalty**2)), derivative+0.05*penalty
    model = minimize(loss,np.full(len(dims),0.4),jac=True,method='L-BFGS-B',bounds=[(0,8)]*len(dims))
    assert np.isfinite(model.fun)
    scores = -(X[len(repeated):] @ model.x.astype(np.float32))
    result = np.full((len(valid),int(bank.max())+1),-np.inf)
    for k,label in enumerate(bank):
        result[:,label] = np.maximum(result[:,label],scores[:,k])
    return result


def evaluate(name, scores, frame, ids, mapping):
    labels = {v:k for k,v in mapping.items()}
    report = {}
    refs = frame.iloc[ids].sign.tolist()
    for key,values in scores.items():
        predicted = [labels[i] for i in values.argmax(axis=1)]
        metrics = compute_track2_metrics(predicted,refs,data_dir=DATA)
        report[key] = dict(score=round(metrics['t2_score'],6),correct=sum(a==b for a,b in zip(predicted,refs)))
    print(name,report,flush=True)
    return report


def main():
    _,train,test,mapping = load_aida_tables(DATA)
    frame = pd.concat([train,test[test.task_type=='recognition']],ignore_index=True)
    archive = np.load(DEST/'features.npz')
    assert (archive['ids']==frame.sequence_id.astype(str).to_numpy()).all()
    features = archive['features']
    dims = archive['dims']
    baseline = json.loads((FINALS/'motion_match/pair_validation.json').read_text())
    results = {}
    for name in ['fold0','fold1','retro','test']:
        split = np.load(DEST/f'{name}.npz')
        fit, valid = split['fit'],split['valid']
        assert not set(fit).intersection(valid) and max(fit)<len(train)
        path = DEST/f'{name}_scores.npy'
        physical = fit_distance(features,dims,fit,valid,train.label_id.to_numpy())
        np.save(path,physical)
        learned = relative(np.log(np.maximum(split['probs'],1e-20)))
        fused = relative(physical)+learned
        # Penalize labels that score highly for many different queries.
        crowd = np.partition(fused,-5,axis=0)[-5:].mean(axis=0)
        adjusted = fused-0.5*crowd
        methods = {'anatomy':physical,'fused':fused,'scaled':adjusted}
        if name!='test':
            results[name] = evaluate(name,methods,frame,valid,mapping)
            results[name]['previous'] = baseline['former_semifinal_test' if name=='retro' else name]['combined']
    (DEST/'validation.json').write_text(json.dumps(results,indent=2))
    choice = max(methods,key=lambda key:sum(results[f][key]['score'] for f in ('fold0','fold1')))
    print('Candidate',choice,flush=True)
    source = pd.read_csv(FINALS/'motion_match/submission_bilstm_fourth.csv',keep_default_na=False)
    assert source[['sequence_id','task_type']].equals(test[['sequence_id','task_type']])
    mask = source.task_type=='recognition'
    assert frame.iloc[valid].sequence_id.tolist()==source[mask].sequence_id.tolist()
    inverse = {v:k for k,v in mapping.items()}
    result = source.copy()
    result.loc[mask,'prediction'] = [inverse[i] for i in methods[choice].argmax(axis=1)]
    load_official_metric_module(DATA)._align(source,result,'sequence_id')
    assert result[~mask].equals(source[~mask]) and result.loc[mask,'prediction'].isin(mapping).all()
    result.to_csv(DEST/'submission_anatomy.csv',index=False)
    print('Changed',int((source.prediction!=result.prediction).sum()),flush=True)


if __name__=='__main__':
    main()
