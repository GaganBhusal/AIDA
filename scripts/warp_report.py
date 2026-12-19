"""Check all logs, pair the same resamples, and export only validated local predictions."""
import numpy as np
import pandas as pd
from collections import Counter
from warp_score import (OUT,D,DATA,LOG,read,save,digest,cases,checkpoint,STEPS,FOLDS,ARMS,
                        RECIPES,MODES,load_aida_tables,suite,tables,compute_track1_metrics,textname,interval)
def verify():
    events=[__import__('json').loads(x) for x in (OUT/'events.jsonl').read_text().splitlines()]
    def key(e):return e['track'],e['split'],e['arm'],e['seed']
    done={key(e):e for e in events if e['event']=='done'}
    pred={e['path']:e for e in events if e['event']=='predict'}
    counts=Counter();updates=Counter();aux=Counter()
    for t in ['T1','T2']:
        for f,seed in cases(t,'confirm'):
            first=[]
            for arm in ARMS[1:]:
                k=(t,f,arm,seed)
                p=checkpoint(*k)
                z=pred[p.with_suffix('.npz').name]
                assert digest(p)==done[k]['sha256']==z['checkpoint']
                assert digest(p.with_suffix('.npz'))==z['sha256']
                assert z['verified']==(f=='test')
                curve=[e for e in events if e['event']=='loss' and key(e)==k]
                assert curve[-1]['step']==STEPS[t] and np.isfinite([e['value'] for e in curve]).all()
                first.append(curve[0]['value'])
                counts[t]+=1;updates[t]+=STEPS[t]
                if arm=='warp':
                    q=[e for e in events if e['event']=='dtw' and (e['track'],e['split'],e['seed'])==(t,f,seed)]
                    assert q[0]['step']==4 and q[-1]['step']==STEPS[t]//4*4
                    assert np.isfinite([e['value'] for e in q]).all()
                    aux[t]+=STEPS[t]//4
            assert np.isclose(*first,atol=1e-4)
    assert len(done)==len(pred)==sum(counts.values())==84
    return dict(training=counts,updates=updates,dtw_updates=aux,reloaded=sum(e['verified'] for e in pred.values()),
                start=min(e['time'] for e in events if e['event']=='fit'),end=max(e['time'] for e in done.values()))

def summary():
    old=read(D/'exclusions.json')
    scores={f:read(OUT/f'{f}_metrics.json') for f in FOLDS+['retro']}
    draws={f:dict(np.load(OUT/f'{f}_draws.npz')) for f in scores}
    result={};extra={}
    a,_,_,sp,_=tables()
    for m in MODES:
        result[m]={}
        for block,fs in [('five',FOLDS),('later',FOLDS[2:]),('replay',['retro'])]:
            means={k:np.mean([scores[f][m][k] for f in fs],0).tolist() for k in scores['fold0'][m]}
            pairs={}
            for k in means:
                for b in ['baseline_sync','baseline_dtw','baseline_'+k.split('_')[1],'trim_'+k.split('_')[1]]:
                    if k==b:continue
                    delta=np.mean([draws[f][m+'_'+k]-draws[f][m+'_'+b] for f in fs],0)
                    pairs[k+' vs '+b]=dict(diff=means[k][2]-means[b][2],ci=interval(delta),
                        wins=sum(scores[f][m][k][2]>scores[f][m][b][2] for f in fs))
            result[m][block]=dict(means=means,paired=pairs)
        extra[m]={}
        for k in result[m]['five']['means']:
            refs=[];hyps=[]
            for j in range(5):
                refs.extend(a.iloc[sp['group'+str(j)][1]].phrase.tolist())
                hyps.extend(read(OUT/f'strict{j}_words.json')[m][textname(k)])
            item=dict(translation=compute_track1_metrics(hyps,refs,data_dir=DATA)['t1_score'])
            for kind,n,total in [('strict',4,233),('novel',5,239)]:
                hits=[]
                for i in range(n):
                    with np.load(OUT/f'{kind}{i}_signs.npz') as v:
                        hits.extend((v[m+'_'+k]==v['labels']).tolist())
                assert len(hits)==total
                item[kind]=sum(hits)
            if k in ('baseline_sync','baseline_dtw','baseline_hybrid'):
                prev=old[m][dict(baseline_sync='crop_sync',baseline_dtw='crop_dtw_only',baseline_hybrid='crop_dtw')[k]]
                assert all(np.isclose(item[z],prev[z]) for z in item)
            extra[m][k]=item
    save(OUT/'summary.json',dict(summary=result,exclusion=extra,folds=scores))
    return result,extra

def export():
    s=suite();mapping=load_aida_tables(DATA)[3];inv={v:k for k,v in mapping.items()}
    words=read(OUT/'test_words.json')['clean']
    z=np.load(OUT/'test_signs.npz')
    csv=lambda path:pd.read_csv(path,dtype=str,keep_default_na=False)
    template=csv(DATA/'sample_submission.csv')
    mask=template.task_type.eq('translation')
    assert len(template)==174 and template.sequence_id.is_unique and mask.sum()==50
    baselines={'sync':'crop_sync','dtw':'crop_dtw_only','hybrid':'crop_dtw'}
    files={}
    for arm in ARMS:
        for recipe in RECIPES:
            k=arm+'_'+recipe
            df=template.copy()
            df.loc[mask,'prediction']=words[textname(k)]
            df.loc[~mask,'prediction']=[inv[i] for i in z['clean_'+k]]
            assert df.prediction.str.strip().ne('').all() and df.loc[~mask,'prediction'].isin(mapping).all()
            s.metric._align(template,df,'sequence_id')
            if recipe in baselines:
                ref=csv(D/f'submission_{baselines[recipe]}.csv')
                if arm=='baseline':assert df.equals(ref)
            if arm=='baseline':continue
            path=OUT/f'submission_{k}.csv'
            df.to_csv(path,index=False)
            assert csv(path).equals(df)
            files[k]=dict(path=path.name,sha256=digest(path),changed=df.prediction.ne(ref.prediction).groupby(df.task_type).sum().to_dict() if recipe!='solo' else None)
    return files

def report(result,extra):
    lines=['# Matched training comparisons','',
           'Each row combines translation and recognition at equal weight. The first two columns for each condition show the component scores. Higher is better. [Protocol](protocol.md) · [All scores](summary.json) · [Audit](audit.json)','',
           'Baseline uses the original inference crop. Trim trains on cropped clips. Warp adds a DTW loss during training. Sync uses the 20% fixed-time matcher, hybrid the 20% DTW matcher, and DTW replaces the whole recognition ensemble with the DTW matcher. Solo uses the new networks alone with the usual duration prior and recognition density correction.','']
    for m in MODES:
        lines+=['## '+('Unmodified validation clips' if m=='clean' else 'Simulated camera change and noise'),'',
            '| Method | T1 | T2 | Five folds | Folds 2–4 | Replay | T1 signer | T2 signer / 233 | Novel / 239 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k,d in result[m]['five']['means'].items():
            e=extra[m][k]
            vals=d+[result[m][g]['means'][k][2] for g in ['later','replay']]+[e['translation']]
            name=k if k.startswith('baseline') else f'[{k}](submission_{k}.csv)'
            lines.append('| '+name+' | '+' | '.join(f'{v:.5f}' for v in vals)+f" | {e['strict']} | {e['novel']} |")
        lines+=['','### Paired five-fold changes','','95% intervals from 2,000 paired clip resamples within folds. The intervals omit training, signer and model selection uncertainty.','','| Comparison | Change | Low | High | Folds won |','|---|---:|---:|---:|---:|']
        for k,z in result[m]['five']['paired'].items():
            if not k.startswith(('trim_','warp_')) or k.split(' vs ')[0].split('_')[1]!=k.split(' vs ')[1].split('_')[1]:continue
            lines.append(f"| {k} | {z['diff']:+.5f} | {z['ci'][0]:+.5f} | {z['ci'][1]:+.5f} | {z['wins']} |")
        lines+=['']
    (OUT/'comparison.md').write_text('\n'.join(lines))
if __name__=='__main__':
    assert OUT.name=='warp_study'
    audit=verify()
    result,extra=summary()
    audit['files']=export()
    save(OUT/'audit.json',audit)
    report(result,extra)
    print(audit)
