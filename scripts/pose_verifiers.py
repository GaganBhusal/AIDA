"""Refit the historical pair rankers on the same train-only pairs, changing query geometry only."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from pose_raw import OUT, DATA, LOG, suite, load_aida_tables, SELECTED_80_INDICES, digest
from pose_views import simulate, level
from finals_alignment import DEST, FINALS, extract
from finals_temporal import cost_grid, streams_for
from finals_rerank import compare
from finals_motion_match import bilstm
from score_finals_alignment import relative
from transfer_data import metrics


def expand(points):
    raw = np.full((len(points),543,3),np.nan,dtype='f')
    raw[:,SELECTED_80_INDICES] = points[:,:80]
    return raw


def main():
    s = suite()
    _,train,test,_ = load_aida_tables(DATA)
    frame = pd.concat([train,test[test.task_type=='recognition']],ignore_index=True)
    n = len(train)
    idx = np.load(OUT/'T2_raw.npz')
    assert np.array_equal(idx['ids'],frame.sequence_id.to_numpy(dtype=str))
    points,o = idx['x'],idx['offsets']
    temporal = np.load(DEST/'temporal.npz')
    anatomy = np.load(DEST/'features.npz')
    assert np.array_equal(idx['ids'],temporal['ids']) and np.array_equal(idx['ids'],anatomy['ids'])
    q = temporal['q']
    assert np.array_equal(q,np.unique(np.concatenate([v for _,v in s.splits.values()])))
    streams = []
    desc = []
    # Feed in-memory transformed rows through the exact earlier feature functions.
    # Only the NPZ read is substituted. No source landmarks are overwritten.
    def load(key):
        i,mode = key
        raw = points[o[i]:o[i+1]]
        if mode!='raw' and i<n:
            raw = simulate(raw,430000+int(i))
        if mode=='fixed':
            raw = level(raw)
        return expand(raw)
    def from_path(p):
        number,mode = Path(p).name.split('_')
        return load((int(number),mode))
    with patch('finals_alignment.load_aida_npz',side_effect=from_path):
        for i in range(n):
            streams.append(streams_for(f'{i}_raw'))
        for tag in ('damaged','fixed'):
            for i in q:
                streams.append(streams_for(f'{i}_{tag}'))
                desc.append(extract(f'{i}_{tag}')[0])
    print('Extracted streams',len(streams),flush=True)
    d = len(q)
    count = len(frame)
    extra = np.arange(count,count+2*d)
    expanded_q = np.r_[q,extra]
    def rankers(x,key):
        for f,(fit,val) in s.splits.items():
            loc = np.searchsorted(q,val)
            valid = np.r_[val,extra[loc],extra[loc+d]]
            scores = compare(x,expanded_q,fit,valid,s.labels)
            orig,broken,fixed = np.split(scores,3)
            old = np.load(DEST/f'{f}_dual.npz')[key]
            assert np.array_equal(orig.argmax(1),old.argmax(1)),(f,key,'old score mismatch')
            p = OUT/f'{f}_{key}_rank.npz'
            np.savez(p,fit=fit,val=val,clean=orig,damaged=broken,stress=fixed)
            LOG.add('ranker',model=key,split=f,sha256=digest(p),source=digest(__file__))
            print(key,f,'reproduced',flush=True)
    feats = np.concatenate([anatomy['features'],np.stack(desc)])
    dims = anatomy['dims']
    shape = np.empty((len(expanded_q),n,len(dims)),dtype='f')
    for k,block in enumerate(np.split(feats,np.cumsum(dims)[:-1],axis=1)):
        shape[:,:,k] = cdist(block[expanded_q],block[:n])
    rankers(shape,'shape')
    del shape,feats,desc
    # Reuse original training distances including the pairwise masks in compare.
    groups = list(zip(*streams))
    arr = np.empty((len(expanded_q),n,len(groups)*3),dtype='f')
    arr[:d] = temporal['values']
    for k,g in enumerate(groups):
        bank = np.stack(g)
        for j in range(0,2*d,16):
            query = bank[n+j:n+j+16]
            a,b = cost_grid(query,bank[:n])
            arr[d+j:d+j+len(query),:,3*k]=a
            arr[d+j:d+j+len(query),:,3*k+1]=b
        speed = np.diff(bank,axis=1)
        motion = np.concatenate([bank.std(1),np.abs(speed).mean(1),bank[:,-2:].mean(1)-bank[:,:2].mean(1)],axis=1)
        arr[d:,:,3*k+2]=cdist(motion[n:],motion[:n])
        print('temporal',k+1,len(groups),flush=True)
    assert np.isfinite(arr).all()
    rankers(arr,'motion')
    del arr,groups,streams
    paths = dict(fold0=FINALS/'bilstm/track2/fold0_best.pt',fold1=FINALS/'overnight/bilstm/track2/fold1_best.pt',
                 retro=Path('outputs/bilstm_track2/track2_full/seed42_final.pt'),test=FINALS/'bilstm/track2_full/seed42_final.pt')
    for f,path in paths.items():
        fit,v = s.splits[f]
        lookup = {str(Path(r).name):int(j) for r,j in zip(frame.iloc[v].path,v)}
        assert len(lookup)==len(v)
        pred = {}
        for key,mode in [('clean','raw'),('damaged','damaged'),('stress','fixed')]:
            with patch('aida_nsl.data.aida_dataset.load_aida_npz',side_effect=lambda p:load((lookup[Path(p).name],mode))):
                probs = bilstm(path,frame.iloc[v],len(s.mapping))
            if key=='clean':
                assert np.array_equal(probs.argmax(1),np.load(DEST/f'{f}.npz')['probs'].argmax(1))
            pred[key] = relative(np.log(np.maximum(probs,1.e-20)))
        file = OUT/f'{f}_lstm_rank.npz'
        np.savez(file,fit=fit,val=v,**pred)
        LOG.add('legacy_bilstm',split=f,sha256=digest(file))
        print('BiLSTM',f,'reproduced',flush=True)


if __name__=='__main__':
    main()
