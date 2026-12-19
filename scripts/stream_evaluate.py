"""Audit every stream prediction, then compare direct and constrained decoding."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.training.metrics import compute_track1_metrics,load_official_metric_module
from stream_data import OUT,OLD,DATA,LOG,SPLITS,digest,norm,tables,dictionary
from train_stream_lab import ARMS

FOLDS = SPLITS[:5]
GROUPS = [f'group{i}' for i in range(5)]
CORE = ['all','shared','mask','all_mask']
REPEAT = CORE+['speed','occlusion','splice','all_speed']
PACE = ['all','shared','speed','all_speed']
METRIC = load_official_metric_module(DATA)


def score(pred,ref):
    return compute_track1_metrics(pred,ref,data_dir=DATA)['t1_score']


def read(f,model,seed=42,ranking=False):
    if model=='Agreement':
        path = OLD/f'{f}_Agreement.json'
    elif model=='elastic':
        blob = np.load(OUT/f'{f}_shortlist.npz')
        bank = pd.read_csv(DATA/'train_t1.csv').iloc[blob['fit']].phrase.to_numpy()
        return bank[blob['elastic'].argmax(1)].tolist()
    else:
        key = 'rank_' if ranking else ''
        path = OUT/f'{f}_{key}{model}_s{seed}.json'
    return json.loads(path.read_text())


def components(pred,refs):
    # Sufficient statistics for the official unsmoothed corpus BLEU and mean overlaps.
    def one(p,r):
        p,r = map(METRIC._normalize_text,(p,r))
        a,b = p.split(),r.split()
        z = [len(a),len(b),METRIC._rouge_l(p,r),METRIC._chrf_plus_plus(p,r)]
        for i in range(1,5):
            c,d = Counter(METRIC._ngrams(a,i)),Counter(METRIC._ngrams(b,i))
            z.extend([sum((c&d).values()),sum(c.values())])
        return z
    return np.array([one(p,r) for p,r in zip(pred,refs)])


def metric_stats(z,n):
    precision = z[:,4::2]/np.maximum(1,z[:,5::2])
    bleu = np.prod(precision,axis=1)**.25*np.exp(np.minimum(0,1-z[:,1]/np.maximum(z[:,0],1)))
    return .4*bleu+.3*(z[:,2]+z[:,3])/n


def audit():
    a,b,frame,splits,former = tables()
    def refs(f):
        return a.iloc[splits[f][1]].phrase.tolist()
    events = [json.loads(line) for line in (OUT/'events.jsonl').read_text().splitlines()]
    saved = {(r.get('family','direct'),r['model'],r.get('seed',42),r['split']):r['score']
             for r in events if r['event']=='score'}
    allrows = []
    checks = [(arm,42,False) for arm in ARMS]+[(arm,137,False) for arm in REPEAT]
    checks += [(arm,42,True) for arm in list(ARMS)+['restricted','unrestricted','consensus']]
    checks += [(arm,137,True) for arm in REPEAT+['restricted','unrestricted','consensus']]
    checks += [(arm,2026,rank) for arm in PACE for rank in (False,True)]
    checks += [('Agreement',42,False),('elastic',42,False)]
    for arm,seed,ranking in checks:
        family = 'reranked' if ranking else 'direct'
        if arm=='Agreement':
            family = 'previous'
        if arm=='elastic':
            family = 'retrieval'
        row = dict(model=arm,seed=seed,family=family)
        for f in SPLITS:
            pred = read(f,arm,seed,ranking)
            ref = refs(f)
            assert len(pred)==len(ref) and all(s.strip() for s in pred)
            measured = score(pred,ref)
            if family!='previous':
                assert np.isclose(measured,saved[family,arm,seed,f],atol=1e-8)
            row[f] = measured
        row['mean'] = float(np.mean([row[f] for f in FOLDS]))
        row['check'] = float(np.mean([row[f] for f in FOLDS[2:]]))
        if (seed==42 and arm in CORE+['speed','all_speed','Agreement','elastic','unrestricted','restricted','consensus']) or arm in ('weighted','weighted_speed'):
            if arm not in ('weighted','weighted_speed'):
                pred = sum([read(f,arm,seed,ranking) for f in GROUPS],[])
                ref = sum([refs(f) for f in GROUPS],[])
                assert len(pred)==len(a)==len(ref)
                row['signer'] = score(pred,ref)
            text = read('test',arm,seed,ranking)
            row['unique'] = len(set(text))
            row['most'] = max(Counter(text).values())
        allrows.append(row)
    results = {'scores':allrows}
    # Resample matched clips inside each validation fold. This is conditional on the fitted models.
    rng = np.random.default_rng(526)
    draws = {}
    for f in FOLDS:
        n = len(refs(f))
        draws[f] = rng.multinomial(n,np.ones(n)/n,size=2000)
    differences = []
    for left,right,ranking,seeds in [('shared','all',False,[42,137,2026]),('mask','shared',False,[42,137]),
                                      ('all_mask','all',False,[42,137]),
                                      ('speed','shared',False,[42,137,2026]),
                                      ('all_speed','all',False,[42,137,2026]),
                                      ('speed','all_speed',False,[42,137,2026]),
                                      ('speed','all',False,[42,137,2026]),
                                      ('occlusion','shared',False,[42,137]),
                                      ('splice','shared',False,[42,137]),('splice','combined',False,[42]),
                                      ('shared','all',True,[42,137,2026]),('shared','matched',False,[42]),
                                      ('shared','Agreement',True,[42]),
                                      ('speed','shared',True,[42,137,2026]),
                                      ('ctc_shared','ctc_all',False,[42]),('weighted','all',False,[42]),
                                      ('consensus','Agreement',True,[42]),
                                      ('unrestricted','Agreement',True,[42]),
                                      ('restricted','Agreement',True,[42]),
                                      ('consensus','elastic',True,[42,137])]:
        samples,measured = [],[]
        for seed in seeds:
            for f in FOLDS:
                ref = refs(f)
                def stats(arm):
                    pred = read(f,arm,seed,ranking and arm not in ('Agreement','elastic'))
                    z = components(pred,ref)
                    observed = score(pred,ref)
                    assert np.isclose(metric_stats(z.sum(0,keepdims=True),len(z))[0],observed)
                    return observed,metric_stats(draws[f]@z,len(z))
                u,x = stats(left)
                v,y = stats(right)
                samples.append(x-y)
                measured.append(u-v)
        d = np.mean(samples,axis=0)
        differences.append(dict(left=left,right=right,ranking=ranking,seeds=seeds,
                           delta=float(np.mean(measured)),wins=int((np.asarray(measured)>0).sum()),
                           pairs=len(measured),low=float(np.quantile(d,.025)),high=float(np.quantile(d,.975))))
    results['paired'] = differences
    # Prove all controls use exactly the same references and no held-out labels enter filtering.
    import torch
    for f in SPLITS:
        fit,valid = splits[f]
        available = former if f=='retro' else np.arange(len(b))
        exact,_,_ = dictionary(a.iloc[fit].phrase,b.iloc[available].sign)
        def load(mode):
            return torch.load(OUT/f'{f}_pre_{mode}_42.pt',map_location='cpu',weights_only=False)['bank']-len(a)
        shared,matched = load('shared'),load('matched')
        assert np.array_equal(shared,available[exact]) and np.array_equal(load('all'),available)
        assert len(shared)==len(matched) and set(matched)<=set(available[~exact])
        assert Counter(Counter(b.iloc[matched].sign).values())==Counter(Counter(b.iloc[shared].sign).values())
        for arm in ARMS:
            ck = torch.load(OUT/f'{f}_{arm}_s42.pt',map_location='cpu',weights_only=False)
            assert np.array_equal(ck['fit'],fit) and np.array_equal(ck['valid'],valid)
            assert set(ck['words'][4:])==set(' '.join(map(norm,a.iloc[fit].phrase)).split())
    _,_,test,mapping = load_aida_tables(DATA)
    sample = pd.read_csv(DATA/'sample_submission.csv',dtype=str,keep_default_na=False)
    original = pd.read_csv(OLD/'submission_agreement.csv',dtype=str,keep_default_na=False)
    assert original.iloc[:,:2].equals(sample.iloc[:,:2])
    assert original.iloc[:,:2].equals(test[['sequence_id','task_type']].astype(str))
    mask = original.task_type=='translation'
    exports = {}
    for tag,arm,ranking in [('stream','consensus',True),('filtered','restricted',True),('full_vocab','unrestricted',True),
                            ('shared_rank','shared',True),('speed','speed',False),('all_speed','all_speed',False),
                            ('free','all',False),('free_filtered','shared',False),('free_weighted','weighted',False)]:
        pred = read('test',arm,42,ranking)
        sub = original.copy()
        sub.loc[mask,'prediction'] = pred
        assert sub[~mask].equals(original[~mask]) and sub.loc[~mask,'prediction'].isin(mapping).all()
        assert len(sub)==174 and mask.sum()==50 and sub.sequence_id.is_unique and sub.prediction.str.strip().ne('').all()
        METRIC._align(sample,sub,'sequence_id')
        file = OUT/f'submission_{tag}.csv'
        sub.to_csv(file,index=False)
        assert pd.read_csv(file,dtype=str,keep_default_na=False).equals(sub)
        exports[tag] = dict(file=file.name,sha256=digest(file),changed=int((sub.prediction!=original.prediction).sum()),
                            unique=len(set(pred)),most=max(Counter(pred).values()))
        LOG.add('export',track='T1',model=arm,**exports[tag])
    results['exports'] = exports
    results['counts'] = dict(Counter(e['event'] for e in events))
    (OUT/'audit.json').write_text(json.dumps(results,indent=2))
    LOG.add('audit',paired=differences,checks=len(checks),sha256=digest(OUT/'audit.json'))
    print(json.dumps(differences,indent=2))
    lines = ['# Continuous motion to text · experiment log','',
             'All scores use the official Track 1 metric. Means weight the five folds equally. Replay uses the 50 former semifinal examples. '
             'The signer column pools predictions after holding out each translation signer group. A dash indicates an untested condition. '
             'Unique and max repeat count the 50 final translation outputs. They do not measure correctness.','']
    for family in ['direct','reranked','retrieval','previous']:
        lines += ['## '+family.capitalize(),'','| Recipe | Seed | F0 | F1 | F2 | F3 | F4 | Mean | Replay | Signer | Unique | Max repeat |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in sorted(allrows,key=lambda r:-r['mean']):
            if row['family']!=family:
                continue
            cells = [row['model'],str(row['seed'])]+[f'{row[k]:.5f}' if k in row else '—' for k in FOLDS+['mean','retro','signer']]
            cells += [str(row.get(k,'—')) for k in ['unique','most']]
            lines.append('| '+' | '.join(cells)+' |')
        lines.append('')
    lines += ['## Paired changes','','The final columns show the 2.5th and 97.5th percentiles from 2,000 paired clip resamples within folds. '
              'The same draws are used across seeds. Intervals describe clip variability conditional on these trained models and do not account for signer clustering or model selection.','',
              '| First minus second | Seeds | Wins | Difference | Lower | Upper |','|---|---|---:|---:|---:|---:|']
    for r in differences:
        kind = 'reranked' if r['ranking'] else 'direct'
        lines.append(('| '+kind+' · {left} − {right} | {seeds} | {wins}/{pairs} | {delta:+.5f} | {low:+.5f} | {high:+.5f} |').format(**r))
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    audit()
