"""Cross-validate a nonlinear sign verifier using similar and random negative pairs."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from finals_temporal import (DATA, DEST, FINALS, build, evaluate, load_aida_tables,
                              make_cv_splits, relative, save_candidate)


def compare(x, q, fit, valid, labels):
    rng = np.random.default_rng(42)
    bank = labels[fit]
    repeat = np.flatnonzero(np.bincount(bank)[bank]>1)
    rows = np.r_[fit[repeat],valid]
    assert set(fit).isdisjoint(valid) and np.array_equal(q[np.searchsorted(q,rows)],rows)
    n = len(repeat)
    z = x[np.searchsorted(q,rows)[:,None],fit[None,:]]
    self_idx = (np.arange(n),repeat)
    z[self_idx] = np.inf
    # Express each distance relative to this query's nearest references.
    for k in range(z.shape[-1]):
        block = z[:,:,k]
        local = np.partition(block,16,axis=1)[:,16:17]
        floor = max(1e-5,np.median(block[:n])*.12)
        block[:] = np.log1p(np.minimum(block/np.maximum(local,floor),15))
    true = bank[repeat,None]==bank[None,:]
    true[self_idx] = False
    # Sample from neighbors, the full bank, and every available positive.
    near = z[:n].mean(-1)
    near[self_idx] = np.inf
    use = true.copy()
    use[np.arange(n)[:,None],np.argpartition(near,40,axis=1)[:,:40]] = True
    use[np.arange(n)[:,None],rng.integers(0,len(fit),(n,50))] = True
    use[self_idx] = False
    train_x = z[:n][use]
    train_y = true[use]
    assert train_y.sum()==true.sum()
    model = HistGradientBoostingClassifier(learning_rate=.09,max_iter=95,max_leaf_nodes=7,
              min_samples_leaf=24,l2_regularization=1.5,early_stopping=False,random_state=42,
              monotonic_cst=[-1]*train_x.shape[-1])
    model.fit(train_x,train_y,sample_weight=np.where(train_y,4.,1.))
    s = model.decision_function(z[n:].reshape(-1,z.shape[-1])).reshape(len(valid),-1)
    best = np.full((len(valid),int(bank.max())+1),-np.inf)
    for i,label in enumerate(bank):
        best[:,label] = np.maximum(best[:,label],s[:,i])
    assert np.isfinite(best).all()
    return relative(best)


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
        temporal = np.load(DEST/f'{name}_temporal.npz')
        tree = compare(x,q,fit,valid,train.label_id.to_numpy())
        methods = dict(tree=tree,linear=temporal['calibrated'],mixed=tree+temporal['calibrated'])
        if have_neural:
            net = relative(np.log(np.maximum(split['probs'],1e-20)))
            methods.update(tree_net=tree+net,blend=tree+temporal['balanced']+net,
                           balanced=temporal['balanced'])
        np.savez(DEST/f'{name}_tree.npz',**methods)
        if name!='test':
            results[name] = evaluate(name,methods,frame,valid,mapping)
            (DEST/'rerank_validation.json').write_text(json.dumps(results,indent=2))
    choice = max(('tree_net','blend','balanced'),key=lambda k:sum(results[f][k]['score'] for f in ('fold0','fold1')))
    print('Selected',choice)
    save_candidate(methods[choice],frame,test,valid,mapping,'submission_reranked.csv')


if __name__ == '__main__':
    main()
