"""Paired comparisons with consistent scoring, grouped recognition and clip-level translation uncertainty."""
from collections import Counter
import json
import numpy as np
from deep_data import OUT,LOG,PREV,FOLDS,GROUPS,tables,suite,digest
from deep_rec import splits,old
from transfer_data import metrics
from deep_decode import decode,compute_track1_metrics,DATA

def read(name):return json.loads((OUT/name).read_text())

def recognition(s,f):
    train,bank,v=splits(s)[f]
    cfg=read('T2_selection.json')
    results={}
    for seed in cfg['seeds']:
        ck=np.load(OUT/f"R_{f}_{cfg['model']}_{seed}.npz")
        assert np.array_equal(ck['val'],v) and np.array_equal(ck['bank'],bank) and np.array_equal(ck['train'],train)
        if f.startswith('novel'):
            assert set(s.labels[train]).isdisjoint(s.labels[v])
        results['seed'+str(seed)]=ck['scores']
        results['linear'+str(seed)]=ck['linear']
    results['new']=.5*(results['seed943']+results['seed287'])
    results['linear']=.5*(results['linear943']+results['linear287'])
    results['previous']=old(s,f,v)
    results['blend']=.5*(results['new']+results['previous'])
    if f in ('fold0','fold1','retro','test'):
        results['complete']=old(s,f,v,True)
        results['complete_blend']=.5*(results['new']+results['complete'])
    return results

def rec_details(s,f,methods):
    train,bank,v=splits(s)[f]
    raw=np.load(PREV/'recognition_quality.npz')['x']
    one=raw[:,4:6].min(1)==0
    y=s.labels
    mismatch=np.array([not np.any((y[bank]==y[i])&(one[bank]==one[i])) for i in v])
    result={}
    for tag,z in methods.items():
        stats=metrics(s,v,z)
        ok=z.argmax(1)==y[v]
        stats.update(mismatch=int(mismatch.sum()),mismatch_right=int(ok[mismatch].sum()),one_hand=int(one[v].sum()),
                     one_right=int(ok[one[v]].sum()),two_right=int(ok[~one[v]].sum()))
        result[tag]=stats
    return result

def text_draws(pred,refs,weights):
    from stream_evaluate import components,metric_stats
    z=components(pred,refs)
    observed=compute_track1_metrics(pred,refs,data_dir=DATA)['t1_score']
    assert np.isclose(metric_stats(z.sum(0,keepdims=True),len(z))[0],observed)
    return metric_stats(weights@z,len(z))

def rec_draws(p,y,w):
    # Each row of w gives multiplicities of the original clips, preserving the union of scored labels.
    from scipy.sparse import csr_matrix
    m=max(p.max(),y.max())+1
    def matrix(labels,values):
        return csr_matrix((values,(np.arange(len(y)),labels)),shape=(len(y),m))
    hits=(p==y).astype(float)
    tp=(matrix(y,hits).T@w.T).T
    both=(matrix(y,np.ones(len(y)))+matrix(p,np.ones(len(y))))
    den=(both.T@w.T).T
    acc=(w@hits)/w.sum(1)
    f1=(2*tp/np.maximum(1.,den)).sum(1)/(den>0).sum(1)
    return .4*acc+.6*f1

def interval(x):return np.quantile(x,[.025,.975]).tolist()

def compare(screen_only=False):
    a,b,frame,sp,former=tables();s=suite()
    rec={};trans={};boot={};folds=FOLDS if screen_only else FOLDS+['retro']
    for f in folds:
        fit,val=sp[f]
        output=decode(f,fit,val,a) if screen_only else read(f+'_t1.json')
        methods=recognition(s,f)
        v=s.splits[f][1]
        if not screen_only:
            with np.load(OUT/f'{f}_density.npz') as d:
                assert np.array_equal(v,d['val']) and np.array_equal(s.splits[f][0],d['train'])
                methods.update({m:d[m] for m in d.files if m not in ('train','val')})
        rec[f]=rec_details(s,f,methods)
        ref=a.iloc[val].phrase.tolist()
        trans[f]={m:compute_track1_metrics(text,ref,data_dir=DATA)['t1_score'] for m,text in output.items()}
        if screen_only:continue
        rng=np.random.default_rng(7200+folds.index(f))
        n=2000
        w=rng.multinomial(len(ref),np.ones(len(ref))/len(ref),size=n)
        orig=text_draws(output['previous'],ref,w)
        row={m:text_draws(output[m],ref,w)-orig for m in ['direct','blend','length_search','switch']}
        y=s.labels[v]
        # Resample clips for official per-fold comparisons. A separate pooled accuracy check clusters by label.
        w=rng.multinomial(len(y),np.ones(len(y))/len(y),size=n)
        def draw(k):
            p=methods[k].argmax(1)
            assert np.isclose(rec_draws(p,y,np.ones((1,len(p))))[0],rec[f][k]['score'])
            values=[]
            for batch in np.array_split(w,5):values.append(rec_draws(p,y,batch))
            return np.concatenate(values)
        row['recognition']=draw('blend')-draw('previous')
        if 'complete' in methods:row['complete_recognition']=draw('complete_blend')-draw('complete')
        row['scaled']=draw('previous_scaled')-draw('previous')
        if 'complete' in methods:row['complete_scaled']=draw('complete_scaled')-draw('complete')
        boot[f]=row
    for m in trans['fold0']:
        print('T1',m,*[round(float(x),5) for x in [np.mean([trans[f][m] for f in fs]) for fs in [FOLDS[:2],FOLDS[2:],FOLDS,folds[-1:]]]],flush=True)
    for m in rec['fold2']:
        print('T2',m,*[round(float(x),5) for x in [np.mean([rec[f][m]['score'] for f in fs]) for fs in [FOLDS[:2],FOLDS[2:],FOLDS,folds[-1:]]]],flush=True)
    if screen_only:return
    comparisons={}
    for name,fs,key in [('five',FOLDS,'recognition'),('check',FOLDS[2:],'recognition'),
                        ('two',FOLDS[:2],'complete_recognition'),('retro',['retro'],'complete_recognition')]:
        avg=lambda key:np.mean([boot[f][key] for f in fs],0)
        t2=avg(key)
        scaled=avg('scaled' if key=='recognition' else 'complete_scaled')
        comparisons[name]={'recognition':interval(t2),'scaled':interval(scaled),
                           'joint_scaled':interval(.5*(avg('length_search')+scaled))}
        for m in ['direct','blend','length_search','switch']:
            t1=avg(m)
            comparisons[name][m]=dict(translation=interval(t1),combined=interval(.5*(t1+t2)))
    result=dict(recognition=rec,translation=trans,intervals=comparisons)
    fs=FOLDS
    y=np.concatenate([s.labels[s.splits[f][1]] for f in fs])
    _,cls=np.unique(y,return_inverse=True)
    rng=np.random.default_rng(3504)
    cnt=np.bincount(cls)
    w=rng.multinomial(len(cnt),np.ones(len(cnt))/len(cnt),size=5000)
    preds={key:np.concatenate([recognition(s,f)[key].argmax(1) for f in fs]) for key in ['previous','blend']}
    before=preds['previous']==y;after=preds['blend']==y
    delta=np.bincount(cls,weights=after.astype(float)-before)
    result['paired_accuracy']=dict(n=len(y),classes=len(cnt),fixed=int((~before&after).sum()),lost=int((before&~after).sum()),
                                     interval=interval((w@delta)/(w@cnt)))
    scaled=np.concatenate([np.load(OUT/f'{f}_density.npz')['previous_scaled'].argmax(1) for f in fs])==y
    delta=np.bincount(cls,weights=scaled.astype(float)-before)
    result['scaled_accuracy']=dict(n=len(y),classes=len(cnt),fixed=int((~before&scaled).sum()),
                                    lost=int((before&~scaled).sum()),interval=interval((w@delta)/(w@cnt)))
    dest=OUT/'matched.json';dest.write_text(json.dumps(result,indent=2))
    LOG.add('matched',sha256=digest(dest),source=digest(__file__))
def novel():
    s=suite();result={}
    for k in range(5):
        f='novel'+str(k)
        result[f]=rec_details(s,f,recognition(s,f))
    dest=OUT/'novel.json';dest.write_text(json.dumps(result,indent=2))
    LOG.add('novel',sha256=digest(dest))
if __name__=='__main__':
    import sys
    if 'novel' in sys.argv:novel()
    else:compare('preview' in sys.argv)
