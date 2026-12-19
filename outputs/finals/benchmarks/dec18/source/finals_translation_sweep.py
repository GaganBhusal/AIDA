"""Validate translation consensus and landmark sentence retrieval on identical clips."""
import argparse
import hashlib
import json
import traceback

import numpy as np
from scipy.spatial.distance import cdist

from finals_benchmark import ROOT, Ledger, FINALS, DATA, ARCHS, digest
from finals_alignment import extract, load_aida_tables, make_cv_splits
from audit_finals_translation import translate, _mbr_consensus_select
from aida_nsl.training.metrics import compute_track1_metrics, load_official_metric_module


def run(log):
    train, _, _, _ = load_aida_tables(DATA)
    folds = make_cv_splits(train,n_folds=5,strategy='kfold',seed=42)
    metric = load_official_metric_module(DATA)
    prior = json.loads((FINALS/'translation_audit/scores.json').read_text())
    descriptors = np.stack([extract(p)[0] for p in train.path])
    for i,(fit,valid) in enumerate(folds):
        f = f'fold{i}'
        assert set(train.iloc[fit].path).isdisjoint(train.iloc[valid].path)
        frame = train.iloc[valid].reset_index(drop=True)
        log.add('split',track='T1',split=f,n_fit=len(fit),n_valid=len(valid),
                hash=hashlib.sha256(fit.tobytes()+valid.tobytes()).hexdigest())
        def score(name,preds):
            m = compute_track1_metrics(preds,frame.phrase.tolist(),data_dir=DATA)
            log.add('score',track='T1',model=name,split=f,n=len(frame),score=m['t1_score'],metrics=m)
            return m['t1_score']
        def consensus(columns):
            return [_mbr_consensus_select(list(options),metric) for options in zip(*columns)]
        # Use training statistics only, and retrieve complete training sentences.
        x = descriptors[fit]
        z = np.clip((descriptors-x.mean(0))/np.maximum(x.std(0),.04),-4,4)
        nearest = cdist(z[valid],z[fit],'cosine').argsort(1)[:,:5]
        choices = [train.iloc[fit[col]].phrase.tolist() for col in nearest.T]
        score('Nearest sentence',choices[0])
        score('Five nearest sentences consensus',consensus(choices))
        if i<2:
            pred = {}
            for name in ARCHS:
                base = FINALS if i==0 and name in ARCHS[:3] else FINALS/'overnight'
                path = base/name/f'track1/{f}_best.pt'
                beam = 3 if name=='bilstm' else 1
                log.add('checkpoint',track='T1',model=name,split=f,path=str(path),sha256=digest(path),beam=beam)
                pred[name] = translate(path,frame,beam)
                result = score(name,pred[name])
                assert abs(result-prior[name][str(i)]['t1_score'])<1e-6
            for n in (3,5):
                score(f'{n} translators consensus',consensus([pred[k] for k in ARCHS[:n]]))
            score('Squeezeformer weighted consensus',consensus([pred[k] for k in ARCHS]+[pred['squeezeformer']]))
        log.summarize()


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--run',required=True)
    args = arg.parse_args()
    log = Ledger(ROOT/args.run)
    log.add('start',stage='translation',seed=42,code=digest(__file__))
    try:
        run(log)
        log.add('finish',stage='translation')
    except BaseException:
        log.add('failure',stage='translation',error=traceback.format_exc())
        raise
    finally:
        log.summarize()
