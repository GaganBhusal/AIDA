"""Rescore every pair with the competition metric. Export only deployable text and labels."""
from collections import Counter
from datetime import datetime
import json
import numpy as np
import pandas as pd
from deep_data import OUT, PREV, LOG, DATA, FOLDS, tables, load_aida_tables, suite, digest
from deep_compare import read, recognition
from deep_rec import splits


def audit_checkpoints(a, b, sp, former, s):
    records = [json.loads(line) for line in (OUT/'events.jsonl').read_text().splitlines()]
    fits = {(r['track'], r['model'], r['split'], r['seed']): r for r in records if r['event']=='fit'}
    paths = set()
    totals, counts = Counter(), Counter()
    for r in records:
        if r['event'] not in ('finished','encoder_only'):
            continue
        track, mode, f, seed = (r[k] for k in ('track','model','split','seed'))
        run = fits[track, mode, f, seed]
        assert run['time'] <= r['time']
        if r['event']=='encoder_only':
            p = OUT/f'{f}_{mode}_{seed}.pt'
            assert mode == 'tuples' and f.startswith('strict')
        else:
            name = OUT/r['path']
            p = name.with_suffix('.pt')
            assert digest(name) == r['sha256']
            with np.load(name) as d:
                val, bank = d['val'], d['bank']
                if track == 'T1':
                    train = d['fit']
                    t, v = sp[f.replace('strict', 'group')]
                    assert np.array_equal(t, train) and np.array_equal(v, val)
                    assert np.isin(bank, former if f=='retro' else np.arange(len(b))).all()
                    assert np.isfinite(d['logits']).all()
                    if f.startswith('strict'):
                        held = set(a.iloc[val].participant_id)
                        assert held.isdisjoint(b.iloc[bank].participant_id) and held.isdisjoint(a.iloc[train].participant_id)
                else:
                    train = d['train']
                    assert not set(bank) & set(val) and np.isfinite(d['scores']).all()
                    if f.startswith('strict'):
                        assert set(b.iloc[train].participant_id).isdisjoint(b.iloc[val].participant_id)
                        assert np.array_equal(bank, train)
                    else:
                        parts = splits(s)[f]
                        assert all(np.array_equal(x,y) for x,y in zip((train,bank,val), parts))
                        if f.startswith('novel'):
                            assert not set(s.labels[train]) & set(s.labels[val])
                            for arm in ('global','tuples','drop','full'):
                                with np.load(PREV/f'{f}_eval_{arm}.npz') as old:
                                    assert all(np.array_equal(old[k],z) for k,z in zip(('train','bank','val'),parts))
                assert not set(train) & set(val)
        assert digest(p) == r['checkpoint'] and p not in paths
        paths.add(p)
        totals[track] += run['steps']
        counts[track] += 1
    assert paths == set(OUT.glob('*.pt')) and len(paths) == len(fits) == 69
    for track in ('T1','T2'):
        choice = read(track+'_selection.json')
        assert choice['protocol'] == digest(OUT/'PROTOCOL.md')
        assert all(choice['time'] < r['time'] for r in fits.values()
                   if r['track'] == track and r['split'] not in ('fold0','fold1'))
    start = min(r['time'] for r in fits.values())
    end = max(r['time'] for r in records if r['event'] in ('finished','encoder_only'))
    return dict(verified=len(paths), fits=counts, updates=totals, start=start, end=end,
                elapsed=(datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds())


def run():
    s = suite()
    a,b,frame,sp,former = tables()
    _,_,test,mapping = load_aida_tables(DATA)
    inv = {v:k for k,v in mapping.items()}
    def csv(path):
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    sample = csv(DATA/'sample_submission.csv')
    original = csv(PREV/'submission_ordered.csv')
    assert sample.iloc[:,:2].equals(test[['sequence_id','task_type']].astype(str))
    assert original.iloc[:,:2].equals(sample.iloc[:,:2])
    audit = audit_checkpoints(a,b,sp,former,s)
    report = read('matched.json')
    # Select complete recognition only where the same model is available for all compared systems.
    candidates = {'length': ('length_search','complete'), 'blended': ('blend','complete'),
                  'joint': ('length_search','complete_blend'), 'density': ('length_search','complete_scaled')}
    scores = {}
    exports = {}
    for f,(_,v) in s.splits.items():
        j = sp[f][1]
        text = read(f+'_t1.json')
        rec = recognition(s, f)
        density = np.load(OUT/f'{f}_density.npz')
        assert np.array_equal(density['val'],v) and np.array_equal(density['train'],s.splits[f][0])
        rec.update({m:density[m] for m in density.files if m not in ('train','val')})
        if f != 'test':
            solution = pd.DataFrame(dict(sequence_id=a.iloc[j].sequence_id.tolist()+b.iloc[v].sequence_id.tolist(),
                task_type=['translation']*len(j)+['recognition']*len(v),prediction=a.iloc[j].phrase.tolist()+b.iloc[v].sign.tolist()))
            scores[f] = {}
            for r in ('previous','blend','new','previous_scaled','complete','complete_blend','complete_scaled'):
                if r not in rec:
                    continue
                signs = [inv[i] for i in rec[r].argmax(1)]
                for t in ('previous','previous_switch','direct','blend','length_search','switch'):
                    sub = solution.copy()
                    sub['prediction'] = text[t] + signs
                    z = s.metric.compute_components(solution, sub)
                    assert np.isclose(z['t1'], report['translation'][f][t])
                    if r in report['recognition'][f]:
                        assert np.isclose(z['t2'], report['recognition'][f][r]['score'])
                    assert np.isclose(z['final'], .5*(z['t1']+z['t2']))
                    scores[f][t+'+'+r] = float(z['final'])
            continue
        assert 'oracle_only' not in text
        for key, (t, r) in dict(candidates, original=('previous','complete'), prior_switch=('previous_switch','complete')).items():
            sub = original.copy()
            mask = sub.task_type.eq('translation')
            sub.loc[mask,'prediction'] = text[t]
            sub.loc[~mask,'prediction'] = [inv[i] for i in rec[r].argmax(1)]
            if key in ('original','prior_switch'):
                assert sub.equals(original if key=='original' else csv(PREV/'submission_switch.csv'))
                continue
            assert sub.columns.equals(sample.columns) and sub.iloc[:,:2].equals(sample.iloc[:,:2])
            assert len(sub)==174 and mask.sum()==50 and sub.sequence_id.is_unique
            assert sub.prediction.str.strip().ne('').all() and sub[~mask].prediction.isin(mapping).all()
            s.metric._align(sample,sub,'sequence_id')
            p = OUT/f'submission_{key}.csv'
            sub.to_csv(p,index=False)
            assert csv(p).equals(sub)
            exports[key] = dict(path=p.name, sha256=digest(p), translation=t, recognition=r,
                changed=(sub.prediction!=original.prediction).groupby(sub.task_type).sum().to_dict())
            LOG.add('export', **exports[key])
    audit.update(scores=scores, exports=exports)
    path = OUT/'audit.json'
    path.write_text(json.dumps(audit,indent=2))
    LOG.add('audit', verified=audit['verified'], sha256=digest(path), source=digest(__file__))
    print({k:v for k,v in audit.items() if k!='scores'})

if __name__=='__main__':
    run()
