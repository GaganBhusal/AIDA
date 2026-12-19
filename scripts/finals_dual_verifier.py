"""Fit a second verifier on hand anatomy, then combine it with the temporal verifier."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from finals_temporal import (DATA, DEST, FINALS, evaluate, load_aida_tables,
                              make_cv_splits, relative, save_candidate)
from finals_rerank import compare


def anatomy(frame,train):
    archive = np.load(DEST/'features.npz')
    assert np.array_equal(archive['ids'], frame.sequence_id.to_numpy(dtype=str))
    q = np.r_[np.flatnonzero(train.label_id.duplicated(keep=False)),np.arange(len(train),len(frame))]
    dims = archive['dims']
    z = np.empty((len(q),len(train),len(dims)),dtype='f')
    for i,block in enumerate(np.split(archive['features'],np.cumsum(dims)[:-1],axis=1)):
        z[:,:,i] = cdist(block[q],block[:len(train)])
    return q,z


def main():
    _,train,test,mapping = load_aida_tables(DATA)
    frame = pd.concat([train,test[test.task_type=='recognition']],ignore_index=True)
    q,x = anatomy(frame,train)
    results = {}
    splits = make_cv_splits(train,n_folds=5,strategy='multishot_cv',seed=42)
    for name in ['fold0','fold1','retro','fold2','fold3','fold4','test']:
        have_neural = name in ('fold0','fold1','retro','test')
        if have_neural:
            split = np.load(DEST/f'{name}.npz')
            fit,valid = split['fit'],split['valid']
        else:
            fit,valid = splits[int(name[-1])]
        tree = np.load(DEST/f'{name}_tree.npz')
        shape = compare(x,q,fit,valid,train.label_id.to_numpy())
        joint = .5*(shape+tree['tree'])
        methods = dict(shape=shape,motion=tree['tree'],joint=joint)
        if have_neural:
            net = relative(np.log(np.maximum(split['probs'],1e-20)))
            methods.update(shape_net=shape+net,joint_net=joint+net,
                           three_way=shape+tree['tree']+net,blend=tree['blend'])
        np.savez(DEST/f'{name}_dual.npz',**methods)
        if name!='test':
            results[name] = evaluate(name,methods,frame,valid,mapping)
            (DEST/'dual_validation.json').write_text(json.dumps(results,indent=2))
    choice = max(('shape_net','joint_net','three_way','blend'),key=lambda k:sum(results[f][k]['score'] for f in ('fold0','fold1')))
    print('Selected',choice)
    save_candidate(methods[choice],frame,test,valid,mapping,'submission_dual.csv')


if __name__ == '__main__':
    main()
