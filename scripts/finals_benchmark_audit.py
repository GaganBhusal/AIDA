"""Check completeness and map local candidate files to reproducible validation scores."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from finals_benchmark import ROOT, Ledger, Benchmark, SCREENS, ALL, DATA, DEST, digest
from finals_replicate import ARCHS, SEEDS, export
from finals_alignment import load_aida_tables


def audit(log):
    events = [json.loads(line) for line in log.path.read_text().splitlines()]
    completed = {r['stage'] for r in events if r['event']=='finish'}
    assert {'checkpoints','encoders','replicate','translation'}<=completed,completed
    fits = [r for r in events if r['event']=='trained']
    assert len({r['path'] for r in fits})==66
    assert all(Path(r['path']).is_file() for r in fits)
    by_model = {(r['track'],r['model'],r['split']):r for r in events if r['event']=='score'}
    suite = Benchmark(log)
    _,_,test,mapping = load_aida_tables(DATA)
    def row(model,f):
        return by_model['T2',model,f]
    def avg(model):
        return np.mean([row(model,f)['score'] for f in SCREENS])
    candidates = {}
    for arch,tag in zip(ARCHS,('bigru','tcn')):
        for seed in SEEDS:
            model = f'{arch} s{seed} + dual'
            candidates[model] = f'{tag}_seed{seed}_dual'
        candidates[arch+' 3 seeds + dual'] = f'{tag}_dual'
    candidates['GRU and TCN 3 seeds + dual'] = 'gru_tcn_dual'
    best = max(candidates,key=avg)
    results = []
    for f in SCREENS+['retro','test']:
        dual = np.load(DEST/f'{f}_dual.npz')['three_way']
        predictions,means = {},[]
        for arch in ARCHS:
            scores = []
            for seed in SEEDS:
                suffix = '' if seed==42 and f!='test' else f'_s{seed}'
                data = np.load(log.folder/f'{f}_{arch}_all{suffix}.npz')
                if f!='test':
                    assert np.array_equal(data['valid'],suite.splits[f][1])
                scores.append(data['scores'])
                predictions[f'{arch} s{seed} + dual'] = dual+scores[-1]
            means.append(np.mean(scores,axis=0))
            predictions[arch+' 3 seeds + dual'] = dual+means[-1]
        predictions['GRU and TCN 3 seeds + dual'] = dual+np.mean(means,axis=0)
        for model,score in predictions.items():
            pred = score.argmax(1)
            if f=='test':
                tag = candidates[model]
                path = log.folder/f'submission_{tag}.csv'
                if not path.exists() and model==best:
                    export(suite,pred,test,tag)
                if not path.exists():
                    continue
                file = pd.read_csv(path,dtype=str,keep_default_na=False)
                sample = pd.read_csv(DATA/'sample_submission.csv',dtype=str,keep_default_na=False)
                original = pd.read_csv(DEST/'submission_dual.csv',dtype=str,keep_default_na=False)
                mask = file.task_type=='recognition'
                assert list(file.columns)==list(sample.columns) and file.iloc[:,:2].equals(sample.iloc[:,:2])
                assert file[~mask].equals(original[~mask]) and file.prediction.str.strip().ne('').all()
                assert np.array_equal(file.loc[mask,'prediction'].map(mapping),pred)
                suite.metric._align(sample,file,'sequence_id')
                results.append(dict(model=model,file=path.name,sha256=digest(path),changed=int((file.prediction!=original.prediction).sum()),
                                    mean01=float(avg(model)),retro=row(model,'retro')['score']))
            else:
                ref = suite.labels[suite.splits[f][1]].tolist()
                value = .4*suite.metric._accuracy(pred.tolist(),ref)+.6*suite.metric._macro_f1(pred.tolist(),ref)
                assert abs(value-row(model,f)['score'])<1e-8
    results.sort(key=lambda item:-item['mean01'])
    counts = Counter(r['event'] for r in events)
    log.add('audit',selected_by_folds=best,counts=counts,results=results)
    (log.folder/'manifest.json').write_text(json.dumps(results,indent=2)+'\n')
    lines = ['# Local submission comparison','',
             'All candidates keep the 50 translations from the original dual file. Changed counts compare the 124 recognition rows with that file.',
             'The first two folds guided model selection. The semifinal replay is a separate check with some overlapping examples. '
             'These are recognition scores only. No file was uploaded.','',
             '| Candidate | Recognition mean 0–1 | Semifinal replay | Changes | File |','|---|---:|---:|---:|---|',
             f"| Original dual | {avg('Original dual'):.5f} | {row('Original dual','retro')['score']:.5f} | 0 | [Original](../../alignment/submission_dual.csv) |"]
    for r in results:
        lines.append("| {model} | {mean01:.5f} | {retro:.5f} | {changed} | [{file}]({file}) |".format(**r))
    lines += ['', '## Training set comparison','',
              'Each value is the mean of the five held-out fold scores for an encoder on its own, with seed 42. The one-example condition reduces both training and the reference library.','',
              '| Encoder | All examples | One per sign |','|---|---:|---:|']
    for arch in ('BiGRU','DilatedTCN','ConvAttention','New encoders'):
        scores = [np.mean([row(arch+' '+arm,f)['score'] for f in ALL[:5]]) for arm in ('all','one')]
        lines.append(f'| {arch} | {scores[0]:.5f} | {scores[1]:.5f} |')
    lines += ['','[Full per-fold comparison](comparison.md) · [Event log](events.jsonl) · [File checksums](manifest.json)']
    (log.folder/'candidates.md').write_text('\n'.join(lines)+'\n')
    log.summarize()
    print('\n'.join(lines))


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--run',required=True)
    audit(Ledger(ROOT/arg.parse_args().run))
