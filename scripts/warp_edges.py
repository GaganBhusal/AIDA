"""Is any change concentrated in clips whose edges were actually trimmed?"""
from warp_score import D,OUT,FOLDS,tables,suite,read,save,compute_track1_metrics,DATA,ARMS,RECIPES
import numpy as np

def strata(task):
    a,_,_,sp,_=tables()
    s=suite()
    bounds=np.load(D/f'{task}_trim.npz')['bounds']
    trimmed=bounds[:,5:].sum(1)>0
    ids=[];refs=[];preds={}
    for f in FOLDS:
        if task=='T1':
            ix=sp[f][1]
            refs.extend(a.iloc[ix].phrase.tolist())
            for k,v in read(OUT/f'{f}_words.json')['clean'].items():
                preds.setdefault(k,[]).extend(v)
        else:
            ix=s.splits[f][1]
            with np.load(OUT/f'{f}_signs.npz') as d:
                refs.extend(d['labels'].tolist())
                for arm in ARMS:
                    for recipe in RECIPES:
                        k=arm+'_'+recipe
                        preds.setdefault(k,[]).extend(d['clean_'+k].tolist())
        ids.extend(ix.tolist())
    assert len(set(ids))==len(ids)==(281 if task=='T1' else 409)
    report={}
    for group,mask in [('all',np.ones(len(ids),bool)),('trimmed',trimmed[ids]),('unchanged',~trimmed[ids])]:
        r=np.array(refs)[mask]
        z={'n':int(mask.sum())}
        for k,v in preds.items():
            y=np.array(v)[mask]
            base=np.array(preds[k.replace('warp','baseline').replace('trim','baseline')])[mask]
            z[k]=dict(correct=int((y==r).sum()),changed=int((y!=base).sum()),
                gained=int(((y==r)&(base!=r)).sum()),lost=int(((y!=r)&(base==r)).sum()))
            if task=='T1':
                z[k]['no_overlap']=sum(not set(x.split()).intersection(t.split()) for x,t in zip(y,r))
                z[k]['pooled']=compute_track1_metrics(y.tolist(),r.tolist(),data_dir=DATA)['t1_score']
        report[group]=z
    save(OUT/(task+'_edges.json'),report)
    for group,z in report.items():
        print(task,group,z['n'],{k:(v['correct'],v.get('no_overlap')) for k,v in z.items() if k!='n'})
if __name__=='__main__':
    import sys
    for task in sys.argv[1:] or ['T1','T2']:strata(task)
