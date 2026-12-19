"""Verify every split, checkpoint, reused feature cache and answer before export."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pose_raw import OUT, BASE, LOG, DATA, FOLDS, tables, suite, read, save, digest, load_aida_tables
from pose_train import ARMS, STEPS, checkpoint, text_parts, rec_parts
from pose_eval import cases, cache, source
from pose_score import PAIRS


def verify():
    records = list(map(json.loads,(OUT/'events.jsonl').read_text().splitlines()))
    def ident(e):
        return e['track'],e['split'],e['arm'],e['seed']
    starts = {ident(e):e for e in records if e['event']=='fit'}
    complete = {ident(e):e for e in records if e['event']=='done'}
    predictions = {e['path']:e for e in records if e['event']=='predictions'}
    reloads = {e['path']:e for e in records if e['event']=='reloaded'}
    events = {e['track']:e for e in records if e['event']=='lock'}
    assert all(digest(OUT/r['path'])==r['sha256'] for r in records if r['event']=='features')
    checks = set()
    weights = set()
    updates = Counter()
    counts = Counter()
    a,b,_,sp,former = tables()
    s = suite()
    for task in ('T1','T2'):
        config = read(task+'_choice.json')
        chosen = config['arm']
        assert config['protocol']==digest(OUT/'PROTOCOL.md') and chosen==events[task]['arm']
        expected = [(arm,f,seed) for arm in ARMS for f,seed in cases(task,'screen')]
        expected += [(arm,f,seed) for arm in (chosen,'old') for f,seed in cases(task,'confirm')]
        for arm,f,seed in sorted(set(expected)):
            p = cache(task,f,arm,seed)
            src = source(task,f,arm,seed)
            assert digest(p)==predictions[p.name]['sha256']
            h = digest(src)
            assert h==predictions[p.name]['checkpoint']
            if f=='test':
                assert digest(p)==reloads[p.name]['sha256']
            if arm!='old':
                key = task,f,arm,seed
                assert complete[key]['sha256']==h and complete[key]['steps']==STEPS[task]
                assert starts[key]['time']<complete[key]['time']
                if f not in FOLDS[:2] or seed!=943:
                    assert starts[key]['time']>events[task]['time']
                curves = [e for e in records if e['event']=='loss' and ident(e)==key]
                assert curves[-1]['step']==STEPS[task] and np.isfinite([r['value'] for r in curves]).all()
                weights.add(src)
                counts[task]+=1
                updates[task]+=STEPS[task]
            with np.load(p) as d:
                if task=='T1':
                    train,bank,val = text_parts(a,b,sp,former,f)
                    assert np.isfinite(d['clean_logits']).all()
                    if f.startswith('strict'):
                        assert not set(a.iloc[val].participant_id) & set(b.iloc[bank].participant_id)
                else:
                    train,bank,val,labels = rec_parts(s,f)
                    assert not set(bank)&set(val)
                    assert np.isfinite(d['clean']).all()
                    if f.startswith('novel'):
                        assert not set(labels[train]) & set(labels[val])
                    if f.startswith('strict'):
                        assert not set(b.iloc[train].participant_id) & set(b.iloc[val].participant_id)
                assert not set(train)&set(val)
                assert all(np.array_equal(d[k],ix) for k,ix in [('train',train),('bank',bank),('val',val)])
            checks.add(p.name)
    assert set(OUT.glob('*.pt'))==weights and len(weights)==len(complete)==len(starts)
    assert checks==set(predictions)
    return dict(fits=counts,updates=updates,checkpoints=len(weights),prediction_files=len(checks),
                reloaded=len(reloads),start=min(r['time'] for r in starts.values()),
                end=max(r['time'] for r in complete.values()))


def export():
    audit = verify()
    _,_,test,mapping = load_aida_tables(DATA)
    inv = {i:w for w,i in mapping.items()}
    s = suite()
    csv = lambda p:pd.read_csv(p,keep_default_na=False,dtype=str)
    sample = csv(DATA/'sample_submission.csv')
    old = csv(BASE/'submission_density.csv')
    assert sample.iloc[:,:2].equals(test[['sequence_id','task_type']].astype(str))
    assert sample.iloc[:,:2].equals(old.iloc[:,:2]) and sample.columns.equals(old.columns)
    t = read('test_translations.json')
    r = np.load(OUT/'test_recognition.npz')
    assert np.array_equal(r['val'],s.splits['test'][1])
    PAIRS.update(geometry=('corrected','complete_aligned'),fusion=('mix','complete_fusion'),core=('mix','core_fusion'))
    choices = {'core':'core','geometry':'geometry','fusion':'fusion','baseline':'full_density','aligned':'frozen_aligned','retrained':'retrained',
               'mixed':'mix','ensemble':'ensemble'}
    exports = {}
    for name,choice in choices.items():
        x,y = PAIRS[choice]
        assert x in ('old','corrected','trained','mix') and y in ('full','corrected','trained','mix','ensemble_aligned','complete_aligned','complete_fusion','core_fusion')
        pred = sample.copy()
        mask = pred.task_type.eq('translation')
        assert mask.sum()==50 and (~mask).sum()==124 and pred.sequence_id.is_unique
        pred.loc[mask,'prediction'] = t[x]
        pred.loc[~mask,'prediction'] = [inv[j] for j in r[y].argmax(1)]
        assert pred.prediction.str.strip().ne('').all() and pred[~mask].prediction.isin(mapping).all()
        assert pred.iloc[:,:2].equals(sample.iloc[:,:2])
        s.metric._align(sample,pred,'sequence_id')
        if name=='baseline':
            assert pred.equals(old)
            continue
        path = OUT/f'submission_pose_{name}.csv'
        pred.to_csv(path,index=False)
        assert csv(path).equals(pred)
        exports[name] = dict(path=path.name,sha256=digest(path),recipe=choice,
            changed=pred.prediction.ne(old.prediction).groupby(pred.task_type).sum().to_dict(),
            unique=pred.groupby('task_type').prediction.nunique().to_dict())
        LOG.add('export',**exports[name])
    audit['files'] = exports
    save('audit.json',audit)
    print(audit)


if __name__=='__main__':
    export()
