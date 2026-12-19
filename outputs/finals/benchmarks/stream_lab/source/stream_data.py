"""Variable-duration streams, per-fold dictionaries, and leakage checks."""
from pathlib import Path
import hashlib
import json
import unicodedata
import os

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from aida_nsl.data.aida_dataset import load_normalized_clip, load_aida_tables
from aida_nsl.data.augmentations import resample_sequence
from aida_nsl.data.splits import make_cv_splits
from finals_benchmark import DATA,ROOT,Ledger,digest

OUT = ROOT/os.getenv('STREAM_RUN','stream_lab')
OLD = ROOT/'translation_lab'
LOG = Ledger(OUT)
SPLITS = ['fold0','fold1','fold2','fold3','fold4','retro']
T = 128


def norm(s):
    return ' '.join(unicodedata.normalize('NFC',str(s)).split())


def stream(path):
    # Only the two hands, shoulder frame, elbows, pose wrists, nose, two eye
    # anchors and lip contour contribute. Upper-body normalization is per clip.
    p = load_normalized_clip(DATA/path,max_seq_len=2048)
    n = min(T,max(16,int(np.ceil(len(p)/3))))
    p = resample_sequence(gaussian_filter1d(p,.95,axis=0),n)
    pieces = []
    for start in [0,21]:
        hand = p[:,start:start+21]
        local = hand[:,1:]-hand[:,:1]
        size = np.linalg.norm(local[:,8],axis=-1)
        scale = max(.05,float(np.median(size[size>0]))) if np.any(size>0) else .05
        local = local/scale
        local[:,:,2] *= .6
        pieces.append(local.reshape(n,60))
    wr = p[:,[0,21],:2]
    pieces.extend([wr.reshape(n,4),(wr-p[:,62:63,:2]).reshape(n,4),p[:,74:78,:2].reshape(n,8),
                   wr[:,0]-wr[:,1]])
    lip = p[:,42:62,:2]
    eyes = np.linalg.norm(p[:,64,:2]-p[:,65,:2],axis=1)
    lip = (lip-lip.mean(1,keepdims=True))/np.maximum(.08,eyes[:,None,None])
    pieces.append((lip-lip.mean(0)).reshape(n,40))
    x = np.concatenate(pieces,axis=1).clip(-4,4)
    assert x.shape==(n,178) and np.isfinite(x).all()
    return np.pad(x,((0,T-n),(0,0))),n


def tables():
    a,b,test,mapping = load_aida_tables(DATA)
    old1,old2,former,_ = load_aida_tables('aida-2026-nsl-semifinal')
    te = test[test.task_type=='translation']
    assert set(a.sequence_id).isdisjoint(b.sequence_id)
    frame = pd.concat([a,b,te],ignore_index=True)
    assert frame.sequence_id.is_unique and frame.path.is_unique
    folds = dict(zip(SPLITS[:5],make_cv_splits(a,5,'kfold',seed=42)))
    folds['retro'] = np.flatnonzero(a.sequence_id.isin(old1.sequence_id)),np.flatnonzero(a.sequence_id.isin(former.sequence_id))
    groups = sorted(a.groupby('participant_id').indices.values(),key=len,reverse=True)
    cases = [g for g in groups if len(g)>=10]+[np.concatenate([g for g in groups if len(g)<10])]
    for i,valid in enumerate(cases):
        folds['group'+str(i)] = np.setdiff1d(np.arange(len(a)),valid),valid
    folds['test'] = np.arange(len(a)),np.arange(len(a)+len(b),len(frame))
    for f,(fit,valid) in folds.items():
        assert not set(fit).intersection(valid) and max(fit)<len(a)
        if f!='test':
            assert len(fit)+len(valid)==len(a)
        if f.startswith('group'):
            assert set(a.iloc[fit].participant_id).isdisjoint(a.iloc[valid].participant_id)
    return a,b,frame,folds,np.flatnonzero(b.sequence_id.isin(old2.sequence_id))


def dictionary(phrases,labels):
    tokens = [norm(p).split() for p in phrases]
    vocab = set(w for words in tokens for w in words)
    exact = np.array([norm(s) in vocab for s in labels])
    ngrams = {tuple(words[j:j+k]) for words in tokens for k in (1,2,3,4) for j in range(len(words)-k+1)}
    multi = np.array([tuple(norm(s).split()) in ngrams for s in labels])
    shared = vocab.intersection(map(norm,labels))
    stats = dict(unique_words=len(vocab),shared=len(shared),total_words=sum(map(len,tokens)),
                 covered=sum(w in shared for words in tokens for w in words),exact_clips=int(exact.sum()),
                 with_multiword=int(multi.sum()),available=len(labels),sentences=len(tokens),
                 complete=sum(all(w in shared for w in words) for words in tokens),
                 partial_or_complete=sum(any(w in shared for w in words) for words in tokens))
    return exact,shared,stats


def prepare():
    a,b,frame,folds,former = tables()
    audit = {}
    for f,(fit,val) in folds.items():
        bank = former if f=='retro' else np.arange(len(b))
        _,_,stats = dictionary(a.iloc[fit].phrase,b.iloc[bank].sign)
        audit[f] = stats
        LOG.add('dictionary',split=f,**stats)
    (OUT/'coverage.json').write_text(json.dumps(audit,indent=2))
    print(audit['test'],flush=True)
    arrays = []
    for i,path in enumerate(frame.path):
        arrays.append(stream(path))
        if i%400==0:
            print('Prepared',i,flush=True)
    x,n = map(np.stack,zip(*arrays))
    dest = OUT/'streams.npz'
    np.savez(dest,x=x.astype('f'),lengths=n,ids=frame.sequence_id.to_numpy(dtype=str))
    LOG.add('features',path=str(dest),sha256=digest(dest),shape=x.shape,
            median_lengths=[float(np.median(n[:len(a)])),float(np.median(n[len(a):len(a)+len(b)]))])


if __name__=='__main__':
    LOG.add('start',stage='prepare',code=digest(__file__))
    prepare()
    LOG.add('finish',stage='prepare')
