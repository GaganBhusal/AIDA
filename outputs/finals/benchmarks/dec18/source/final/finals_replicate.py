"""Repeat the two leading new architectures with additional seeds, then export locally."""
import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from finals_alignment import DATA, DEST, FINALS, extract, load_aida_tables
from finals_benchmark import Benchmark, Ledger, ROOT, digest, ALL
from finals_encoder_sweep import features, fit_model


ARCHS = ('BiGRU','DilatedTCN')
SEEDS = (42,137,2026)


def export(suite, labels, test, tag):
    sample = pd.read_csv(DATA/'sample_submission.csv',keep_default_na=False,dtype=str)
    original = pd.read_csv(DEST/'submission_dual.csv',keep_default_na=False,dtype=str)
    keys = ['sequence_id','task_type']
    assert original[keys].equals(sample[keys]) and original[keys].equals(test[keys].astype(str))
    mask = original.task_type=='recognition'
    inv = {i:w for w,i in suite.mapping.items()}
    result = original.copy()
    result.loc[mask,'prediction'] = [inv[i] for i in labels]
    assert result[~mask].equals(original[~mask]) and result.sequence_id.is_unique
    assert result.prediction.str.strip().ne('').all() and result[mask].prediction.isin(inv.values()).all()
    suite.metric._align(sample,result,'sequence_id')
    path = suite.log.folder/f'submission_{tag}.csv'
    result.to_csv(path,index=False)
    assert pd.read_csv(path,dtype=str,keep_default_na=False).equals(result)
    suite.log.add('export',model=tag,path=str(path),sha256=digest(path),rows=len(result),
                  changed=int((result.prediction!=original.prediction).sum()),translation='unchanged')


def run(suite):
    log = suite.log
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _,_,test,mapping = load_aida_tables(DATA)
    assert mapping==suite.mapping
    x = torch.from_numpy(features(suite.train,log)).to(device)
    steps = 450
    log.add('protocol',architectures=ARCHS,seeds=SEEDS,steps=steps,device=str(device),
            purpose='Seed sensitivity and equal-weight replication of BiGRU and DilatedTCN')
    for f in ALL+['test']:
        dual = np.load(DEST/f'{f}_dual.npz')
        if f=='test':
            clips = np.stack([np.concatenate(extract(p,temporal=True)[1],axis=-1).clip(-4,4)
                              for p in test[test.task_type=='recognition'].path]).astype('f')
            x = torch.cat([x,torch.from_numpy(clips).to(device)])
            fit,valid = np.arange(len(suite.train)),np.arange(len(suite.train),len(x))
            assert np.array_equal(valid,np.load(DEST/'test.npz')['valid'])
            assert np.array_equal(np.load(DEST/'features.npz')['ids'][valid],
                                  test[test.task_type=='recognition'].sequence_id.to_numpy(dtype=str))
        else:
            fit,valid = suite.splits[f]
        means = {}
        first_seed = {}
        for arch in ARCHS:
            trials = []
            for seed in SEEDS:
                if seed==42 and f!='test':
                    source = log.folder/f'{f}_{arch}_all.npz'
                    blob = np.load(source)
                    assert np.array_equal(blob['valid'],valid)
                    scores = blob['scores']
                    log.add('reuse',model=arch,split=f,seed=seed,path=str(source),sha256=digest(source))
                else:
                    scores = fit_model(x,suite.labels,fit,valid,arch,'all',steps,log,f,seed=seed)
                    np.savez(log.folder/f'{f}_{arch}_all_s{seed}.npz',scores=scores,valid=valid)
                trials.append(scores)
                if f!='test' and 'three_way' in dual:
                    suite.score(f'{arch} s{seed} + dual',f,scores+dual['three_way'])
            means[arch] = np.mean(trials,axis=0)
            first_seed[arch] = trials[0]
        means['GRU and TCN'] = np.mean(list(means.values()),axis=0)
        for name,scores in means.items():
            recipe = name+' 3 seeds'
            if f=='test':
                tag = {'BiGRU':'bigru','DilatedTCN':'tcn','GRU and TCN':'gru_tcn'}[name]
                export(suite,(scores+dual['three_way']).argmax(1),test,tag+'_dual')
                if name in ARCHS:
                    export(suite,(first_seed[name]+dual['three_way']).argmax(1),test,tag+'_seed42_dual')
            else:
                suite.score(recipe,f,scores)
                suite.score(recipe+' + verifiers',f,scores+dual['shape']+dual['motion'])
                if 'three_way' in dual:
                    suite.score(recipe+' + dual',f,scores+dual['three_way'])
        log.summarize()


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--run',required=True)
    args = arg.parse_args()
    log = Ledger(ROOT/args.run)
    log.add('start',stage='replicate',files={str(p):digest(p) for p in
             [Path(__file__),Path('scripts/finals_encoder_sweep.py'),Path('scripts/finals_benchmark.py')]})
    try:
        run(Benchmark(log))
        log.add('finish',stage='replicate')
    except BaseException:
        log.add('failure',stage='replicate',error=traceback.format_exc())
        raise
    finally:
        log.summarize()
