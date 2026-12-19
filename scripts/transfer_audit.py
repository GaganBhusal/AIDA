"""Reproduce the two-task scores, compare matched models, and export validated candidates."""
import json
import numpy as np
import pandas as pd
from transfer_data import OUT,OLD,STREAM,log,digest,rec,metrics,baseline,tables,load_aida_tables,DATA
from transfer_recognition import scores,visibility
from stream_evaluate import components,metric_stats

def read(path):return json.loads(path.read_text())
def recognition_stats(z,y):
    # Official F1 averages over the union of observed classes, including incorrect guesses.
    n=z.shape[1]
    out=[]
    for p,t in zip(z,y):
        labels,idx=np.unique(np.r_[p,t],return_inverse=True)
        den=np.bincount(idx)
        match=p==t
        tp=np.bincount(idx[:n][match],minlength=len(den))
        out.append(.4*match.mean()+.6*(2*tp/den).mean())
    return np.array(out)

def run():
    s=rec();a,b,frame,splits,former=tables()
    _,_,test,mapping=load_aida_tables(DATA)
    sample=pd.read_csv(DATA/'sample_submission.csv',keep_default_na=False,dtype=str)
    original=pd.read_csv(STREAM/'submission_shared_rank.csv',keep_default_na=False,dtype=str)
    assert original.iloc[:,:2].equals(test[['sequence_id','task_type']].astype(str))
    assert original.iloc[:,:2].equals(sample.iloc[:,:2])
    inv={v:k for k,v in mapping.items()}
    records=[json.loads(line) for line in (OUT/'events.jsonl').read_text().splitlines()]
    hashes={r['checkpoint'] for r in records if 'checkpoint' in r}
    files=list(OUT.glob('*.pt'))
    assert len(files)==len(hashes) and all(digest(p) in hashes for p in files)
    log.add('checkpoints_verified',count=len(files))
    bundle={'prior':('prior','previous'),'switch':('switch','previous+tuples'),
            'translation':('switch','previous'),'ordered':('ordered','previous+tuples'),
            'analogy':('analogy','previous+tuples'),'voting':('paired','previous+tuples'),
            'motion':('switch','all_aug'),'control':('prior','common'),'matched':('switch','common+tuples')}
    rows={};exports={};mouth={};stats={}
    rng=np.random.default_rng(3681)
    for f,(tr,val) in s.splits.items():
        fit,j=splits[f]
        pred=read(OUT/f'{f}_paths.json')
        z=scores(s,f,[42,137,2026])
        for m in ['lips','mouth_only']:
            ck=np.load(OUT/f'{f}_{m}_42.npz')
            assert np.array_equal(ck['valid'],val) and np.array_equal(ck['fit'],tr)
            if f!='test':mouth.setdefault(m,{})[f]=metrics(s,val,ck['scores'])
        if f!='test':
            solution=pd.DataFrame(dict(sequence_id=a.iloc[j].sequence_id.tolist()+b.iloc[val].sequence_id.tolist(),
                    task_type=['translation']*len(j)+['recognition']*len(val),prediction=a.iloc[j].phrase.tolist()+b.iloc[val].sign.tolist()))
            u=rng.multinomial(len(j),np.ones(len(j))/len(j),size=2000)
            v=rng.integers(len(val),size=(2000,len(val)))
            names=['prior','switch','ordered','analogy']
            stats[f]={}
            for m in names:
                comp=components(pred[m],a.iloc[j].phrase.tolist())
                stats[f][m]=metric_stats(u@comp,len(j))
            for m in ['previous','previous+tuples','common','common+tuples']:
                p=z[m].argmax(1);y=s.labels[val]
                stats[f][m]=recognition_stats(p[v],y[v])
                assert np.isclose(recognition_stats(p[None,:],y[None,:])[0],metrics(s,val,z[m])['score'])
        for tag,(t1,t2) in bundle.items():
            words=pred[t1];signs=[inv[i] for i in z[t2].argmax(1)]
            assert len(words)==len(j) and len(signs)==len(val)
            if f!='test':
                sub=solution.copy()
                sub['prediction']=words+signs
                measured=s.metric.compute_components(solution,sub)
                assert np.isclose(measured['t2'],metrics(s,val,z[t2])['score'])
                rows.setdefault(tag,{})[f]=measured
                log.add('combined',model=tag,split=f,metrics=measured)
            else:
                sub=original.copy();mask=sub.task_type=='translation'
                sub.loc[mask,'prediction']=words;sub.loc[~mask,'prediction']=signs
                if tag=='prior':assert sub.equals(original)
                if tag not in ('switch','ordered','translation'):continue
                assert len(sub)==174 and mask.sum()==50 and sub.sequence_id.is_unique
                assert sub.prediction.str.strip().ne('').all() and sub[~mask].prediction.isin(mapping).all()
                assert sub.columns.tolist()==sample.columns.tolist() and sub.iloc[:,:2].equals(sample.iloc[:,:2])
                s.metric._align(sample,sub,'sequence_id')
                dest=OUT/f'submission_{tag}.csv'
                sub.to_csv(dest,index=False)
                assert pd.read_csv(dest,dtype=str,keep_default_na=False).equals(sub)
                exports[tag]=dict(path=dest.name,sha256=digest(dest),t1=t1,t2=t2,
                    changed=(sub.prediction!=original.prediction).groupby(sub.task_type).sum().to_dict())
                log.add('export',**exports[tag])
    differences={}
    for k,fs in [('five',[f'fold{i}' for i in range(5)]),('two',['fold0','fold1']),('retro',['retro'])]:
        def mean(m):return np.mean([stats[f][m] for f in fs],0)
        t2=mean('common+tuples')-mean('common') if k=='five' else mean('previous+tuples')-mean('previous')
        for m in ['switch','ordered','analogy']:
            t1=mean(m)-mean('prior')
            for name,d in [('T1',t1),('T2',t2),('combined',(t1+t2)/2)]:
                differences[f'{k}_{m}_{name}']=np.quantile(d,[.025,.975]).tolist()
    result=dict(verified=len(files),scores=rows,mouth=mouth,intervals=differences,exports=exports)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2))
    log.add('audit',sha256=digest(OUT/'audit.json'))
    print(json.dumps(exports,indent=2))
    for k,r in rows.items():
        print(k,[(f,round(float((v['t1']+v['t2'])/2),5)) for f,v in r.items()])
if __name__=='__main__':run()
