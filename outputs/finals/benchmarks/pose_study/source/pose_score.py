"""Compare saved predictions with the official evaluator and preserve paired controls."""
from types import SimpleNamespace
from collections import Counter
import json
import numpy as np
import pandas as pd
from pose_raw import OUT, BASE, LOG, FOLDS, GROUPS, DATA, tables, suite, read, save, digest, load_aida_tables
from pose_train import rec_parts, SEEDS
from pose_eval import cache, text_prediction
from deep_compare import rec_draws, text_draws, interval
from transfer_data import metrics
from transfer_repeat import inspect_text
from aida_nsl.training.metrics import compute_track1_metrics


def variants(arm, f):
    seeds = (943,) if f.startswith(('strict','novel')) else SEEDS
    old = lambda key: [('old',s,key) for s in seeds]
    new = lambda key: [(arm,s,key) for s in seeds]
    d = {'old':(old('clean'),'raw_clean'), 'corrected':(old('aligned'),'clean'),
         'trained':(new('clean'),'clean'), 'mix':(old('aligned')+new('clean'),'clean')}
    if f!='test':
        d.update(broken=(old('damaged'),'uncorrected'),fixed=(old('stress'),'stress'),
                 robust=(new('stress'),'stress'),mixed_stress=(old('stress')+new('stress'),'stress'))
    return d


def translation_scores():
    arm = read('T1_choice.json')['arm']
    a,b,_,sp,_ = tables()
    result,pooled,refs = {},{},[]
    for f in FOLDS+['retro','test']+['strict'+str(i) for i in range(5)]:
        fit,val = sp[f.replace('strict','group')]
        pred = {k:text_prediction(a,f,files,prior) for k,(files,prior) in variants(arm,f).items()}
        if not f.startswith('strict'):
            previous = json.loads((BASE/f'{f}_t1.json').read_text())['length_search']
            assert pred['old']==previous, f
        save(f+'_translations.json',pred)
        if f=='test':
            continue
        ref = a.iloc[val].phrase.tolist()
        result[f] = {}
        if f.startswith('strict'):
            refs.extend(ref)
        for k,words in pred.items():
            row = compute_track1_metrics(words,ref,data_dir=DATA)
            row.update(inspect_text(words,ref,a.iloc[fit].phrase.tolist()))
            row.update(n=len(ref),empty_overlap=sum(not set(u.split())&set(v.split()) for u,v in zip(words,ref)),
                       correct_len=sum(len(u.split())==len(v.split()) for u,v in zip(words,ref)))
            result[f][k] = row
            if f.startswith('strict'):
                pooled.setdefault(k,[]).extend(words)
        print('T1',f,{k:round(v['t1_score'],5) for k,v in result[f].items()},flush=True)
    assert len(refs)==len(a)
    result['pooled'] = {k:compute_track1_metrics(v,refs,data_dir=DATA) for k,v in pooled.items()}
    save('translation.json',result)


def reconstruct(f,train,val,combo):
    # Restore the original density ensemble, including the historical weights.
    # Original, synthetic uncorrected, and synthetic corrected queries all use
    # identical fit indices. The actual unlabeled test has a single aligned view.
    families = np.load(OUT/f'{f}_families.npz')
    rankers = [np.load(OUT/f'{f}_{k}_rank.npz') for k in ('shape','motion')]
    if f in ('fold0','fold1','retro','test'):
        rankers.append(np.load(OUT/f'{f}_lstm_rank.npz'))
    for d in rankers:
        assert np.array_equal(d['fit'],train) and np.array_equal(d['val'],val)
    assert np.array_equal(families['train'],train) and np.array_equal(families['val'],val)
    keys = [('clean','clean','old','old','source')]
    if f=='test':
        keys += [('stress','aligned','corrected','mix','aligned')]
    else:
        keys += [('damaged','damaged','broken','broken','damaged'),('stress','stress','fixed','mixed_stress','aligned')]
    for tree,tag,old,new,suffix in keys:
        for count,prefix in ((2,'core'),(3,'complete')):
            if count>len(rankers):
                continue
            projection = 2*families[tag]+sum(d[tree] for d in rankers[:count])
            earlier = .5*(projection/(count+2)+families['tuple_'+tag])
            combined = .5*(earlier+combo[old])
            if suffix=='source':
                key = 'historical' if count==2 else 'full'
                assert np.array_equal(combined.argmax(1),combo[key].argmax(1)),(f,key,'historical mismatch')
            else:
                combo[prefix+'_'+suffix] = combined
                if suffix=='aligned':
                    combo[prefix+'_fusion'] = .5*(earlier+combo[new])


def recognition_scores():
    arm = read('T2_choice.json')['arm']
    s = suite()
    result = {}
    raw = np.load(BASE.parent/'transfer_lab/recognition_quality.npz')['x']
    one = raw[:,4:6].min(1)==0
    for f in FOLDS+['retro','test']+['novel'+str(i) for i in range(5)]+['strict'+str(i) for i in range(4)]:
        train,bank,val,y = rec_parts(s,f)
        combo = {}
        for name,(entries,_) in variants(arm,f).items():
            arrays = []
            for v,seed,key in entries:
                with np.load(cache('T2',f,v,seed)) as d:
                    assert all(np.array_equal(d[k],a) for k,a in [('train',train),('bank',bank),('val',val)])
                    arrays.append(d[key])
            combo[name] = np.mean(arrays,axis=0)
        if not f.startswith(('novel','strict')):
            prior = np.load(BASE/f'{f}_density.npz')
            assert np.array_equal(prior['scaled'].argmax(1),combo['old'].argmax(1))
            combo['historical'] = prior['previous_scaled']
            if 'complete_scaled' in prior:
                combo['full'] = prior['complete_scaled']
            legacy = np.load(OUT/f'{f}_legacy.npz')
            assert np.array_equal(legacy['train'],train) and np.array_equal(legacy['val'],val)
            for tag,target in [('clean','old'),('aligned','mix'),('stress','mixed_stress'),('damaged','broken')]:
                if tag not in legacy:
                    continue
                combo['legacy_'+tag] = legacy[tag]
                combo['ensemble_'+tag] = .5*(legacy[tag]+combo[target])
            reconstruct(f,train,val,combo)
        p = OUT/f'{f}_recognition.npz'
        np.savez(p,val=val,**combo)
        LOG.add('recognition',split=f,sha256=digest(p))
        if f=='test':
            continue
        mismatch = np.array([not np.any((y[bank]==y[i]) & (one[i]==one[bank])) for i in val])
        result[f] = {}
        for k,z in combo.items():
            assert np.isfinite(z).all()
            stats = metrics(SimpleNamespace(labels=y,metric=s.metric),val,z)
            good = z.argmax(1)==y[val]
            stats.update(mismatch=int(mismatch.sum()),mismatch_ok=int(good[mismatch].sum()))
            result[f][k] = stats
        print('T2',f,{k:round(v['score'],5) for k,v in result[f].items()},flush=True)
    save('recognition.json',result)


PAIRS = {
    'density_damaged':('broken','core_damaged'), 'density_fixed':('fixed','core_aligned'),
    'density_fused':('mixed_stress','core_fusion'), 'complete_damaged':('broken','complete_damaged'),
    'complete_fixed':('fixed','complete_aligned'), 'complete_fused':('mixed_stress','complete_fusion'),
    'frozen':('old','old'), 'frozen_aligned':('corrected','corrected'),
    'retrained':('trained','trained'), 'mix':('mix','mix'),
    'original_density':('old','historical'), 'full_density':('old','full'),
    'ensemble':('mix','ensemble_aligned'), 'legacy_before':('old','ensemble_clean'),
    'raw_stress':('broken','broken'), 'corrected_stress':('fixed','fixed'),
    'trained_stress':('robust','robust'), 'blend_stress':('mixed_stress','mixed_stress'),
    'ensemble_stress':('mixed_stress','ensemble_stress'), 'legacy_broken':('broken','ensemble_damaged')
}


def evaluate():
    a,b,_,sp,_ = tables()
    s = suite()
    _,_,_,mapping = load_aida_tables(DATA)
    inv = {v:k for k,v in mapping.items()}
    rows,draws = {},{}
    t1,t2 = read('translation.json'),read('recognition.json')
    for i,f in enumerate(FOLDS+['retro']):
        j = sp[f][1]
        val = s.splits[f][1]
        words = read(f+'_translations.json')
        recog = np.load(OUT/f'{f}_recognition.npz')
        assert np.array_equal(val,recog['val'])
        refs = a.iloc[j].phrase.tolist()
        solution = pd.DataFrame(dict(sequence_id=a.iloc[j].sequence_id.tolist()+b.iloc[val].sequence_id.tolist(),
            task_type=['translation']*len(j)+['recognition']*len(val),prediction=refs+b.iloc[val].sign.tolist()))
        rows[f] = {}
        rng = np.random.default_rng(12850+i)
        n = 2000
        w1 = rng.multinomial(len(j),np.ones(len(j))/len(j),size=n)
        w2 = rng.multinomial(len(val),np.ones(len(val))/len(val),size=n)
        text,sign = {},{}
        for name,(x,y) in PAIRS.items():
            if y not in recog:
                continue
            p = recog[y].argmax(1)
            sub = solution.copy()
            sub['prediction'] = words[x]+[inv[i] for i in p]
            m = s.metric.compute_components(solution,sub)
            assert np.isclose(m['t1'],t1[f][x]['t1_score']) and np.isclose(m['t2'],t2[f][y]['score'])
            rows[f][name] = {k:m[k] for k in ('t1','t2','final')}
            if x not in text:
                text[x] = text_draws(words[x],refs,w1)
            if y not in sign:
                sign[y] = np.concatenate([rec_draws(p,s.labels[val],w) for w in np.array_split(w2,8)])
        draws[f] = {k:np.stack([text[x],sign[y],.5*(text[x]+sign[y])]) for k,(x,y) in PAIRS.items() if k in rows[f]}
    stats = {}
    for tag,folds in [('five',FOLDS),('later',FOLDS[2:]),('screen',FOLDS[:2]),('replay',['retro'])]:
        avg = {k:{metric:float(np.mean([rows[f][k][metric] for f in folds])) for metric in ('t1','t2','final')}
               for k in rows[folds[0]] if all(k in rows[f] for f in folds)}
        changes = {}
        for before,after in [('frozen','mix'),('original_density','ensemble'),('full_density','ensemble'),
                             ('raw_stress','corrected_stress'),('corrected_stress','trained_stress'),
                             ('corrected_stress','blend_stress'),('corrected_stress','ensemble_stress'),
                             ('legacy_broken','ensemble_stress'),('density_damaged','density_fixed'),
                             ('density_fixed','density_fused'),('complete_damaged','complete_fixed'),
                             ('complete_fixed','complete_fused')]:
            if before not in avg:
                continue
            delta = np.mean([draws[f][after]-draws[f][before] for f in folds],axis=0)
            changes[before+' to '+after] = {k:interval(x) for k,x in zip(('t1','t2','final'),delta)}
        stats[tag] = dict(scores=avg,intervals=changes)
        print(tag,{k:round(v['final'],5) for k,v in avg.items()},flush=True)
    save('paired.json',dict(folds=rows,summary=stats))


if __name__=='__main__':
    import sys
    for stage in sys.argv[1:] or ['text','sign','joint']:
        {'text':translation_scores,'sign':recognition_scores,'joint':evaluate}[stage]()
