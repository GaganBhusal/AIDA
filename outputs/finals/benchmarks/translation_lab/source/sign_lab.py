"""Shared, logged inputs for controlled sign translation and recognition trials."""
import os
import hashlib
import json
import traceback
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
import torch

from finals_benchmark import ROOT, DATA, DEST, Ledger, Benchmark, digest, ALL
from finals_alignment import extract, load_aida_tables, make_cv_splits
from aida_nsl.training.metrics import compute_track1_metrics, load_official_metric_module

OUT = ROOT/os.environ.get('AIDA_SIGN_LAB','translation_lab')
PRIOR = ROOT/'dec18'
log = Ledger(OUT)


@contextmanager
def stage(name,code):
    log.add('start',stage=name,code=digest(code),torch=str(torch.__version__),
            device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
            source_hashes={p.name:digest(p) for p in [Path('scripts/sign_lab.py'),Path('scripts/finals_alignment.py'),
                            DATA/'train_t1.csv',DATA/'train_t2.csv',DATA/'metric.py']})
    try:
        yield
    except BaseException:
        log.add('failure',stage=name,error=traceback.format_exc())
        raise
    else:
        log.add('finish',stage=name)


def t1_splits(train):
    t1,_,semi,_ = load_aida_tables('aida-2026-nsl-semifinal')
    splits = dict(zip(ALL[:5],make_cv_splits(train,strategy='kfold',n_folds=5,seed=42)))
    splits['retro'] = (np.flatnonzero(train.sequence_id.isin(t1.sequence_id)),
                       np.flatnonzero(train.sequence_id.isin(semi.sequence_id)))
    for f,(a,b) in splits.items():
        assert len(a)+len(b)==len(train)==len(np.unique(np.r_[a,b]))
        assert set(train.iloc[a].path).isdisjoint(train.iloc[b].path)
        log.add('split',track='T1',split=f,n_train=len(a),n_valid=len(b),
                hash=hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest())
    return splits


def matrix(paths,steps):
    rows = []
    for path in paths:
        pts,s = extract(path,temporal=True,steps=steps)
        eye = np.linalg.norm(pts[:,64,:2]-pts[:,65,:2],axis=-1)
        lip = pts[:,42:62,:2]
        lip = (lip-lip.mean(1,keepdims=True))/np.maximum(eye[:,None,None],.08)
        shape = lip.reshape(steps,-1)
        rows.append(np.concatenate(s+[shape-shape.mean(0)],axis=-1).clip(-4,4))
    x = np.stack(rows).astype('f')
    assert np.isfinite(x).all()
    return x


def dataset(track):
    t1,t2,test,mapping = load_aida_tables(DATA)
    assert set(t1.sequence_id).isdisjoint(t2.sequence_id)
    train = t1 if track=='T1' else t2
    subset = test[test.task_type==('translation' if track=='T1' else 'recognition')].reset_index(drop=True)
    frame = pd.concat([train,subset],ignore_index=True)
    assert frame.sequence_id.is_unique and frame.path.is_unique
    ids = frame.sequence_id.to_numpy(dtype=str)
    file = OUT/f'{track}_inputs.npz'
    if not file.exists():
        x = matrix(frame.path,60 if track=='T1' else 20)
        np.savez(file,ids=ids,x=x)
        log.add('features',track=track,shape=x.shape,sha256=digest(file))
    archive = np.load(file)
    assert np.array_equal(archive['ids'],ids)
    return train,subset,archive['x']


def evaluate_t1(name,split,texts,refs,**extra):
    assert len(texts)==len(refs) and all(s.strip() for s in texts)
    metrics = compute_track1_metrics(texts,refs,data_dir=DATA)
    ctrl = compute_track1_metrics(texts,refs[1:]+refs[:1],data_dir=DATA)
    log.add('score',track='T1',model=name,split=split,n=len(refs),score=metrics['t1_score'],
            metrics=metrics,shuffled_score=ctrl['t1_score'],unique=len(set(texts)),**extra)
    return metrics['t1_score']


if __name__=='__main__':
    with stage('preparation',__file__):
        for task in ('T1','T2'):
            tr,te,x = dataset(task)
            print(task,len(tr),len(te),x.shape,flush=True)
            if task=='T1':
                t1_splits(tr)
            else:
                old = np.load(PRIOR/'train_streams.npz')
                assert np.allclose(x[:len(tr),:,:361],old['x'],atol=1e-5)
