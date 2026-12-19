"""Compare saved data using the original fold definitions. Run from repo root with PYTHONPATH=src:scripts."""
import os
os.environ['POSE_RUN']='review_1628'
import json,csv,hashlib
import pandas as pd
import numpy as np
from pose_raw import OUT as D,suite,tables,FOLDS as folds,DATA,load_aida_tables
from deep_compare import text_draws,rec_draws,interval
root=D.parent
pose=root/'pose_study'
read=lambda f:json.loads(f.read_text())
s=suite()
a,b,_,splits,_=tables()
mapping=load_aida_tables(DATA)[-1]
inv={v:k for k,v in mapping.items()}
pair=read(pose/'paired.json')['folds']
res={}
draws={}
for i,f in enumerate(folds+['retro','test']):
    val=s.splits[f][1]
    fam=np.load(pose/(f+'_families.npz'))
    rec=np.load(pose/(f+'_recognition.npz'))
    text=read(pose/(f+'_translations.json'))
    assert np.array_equal(fam['val'],val) and np.array_equal(rec['val'],val)
    ranks=[np.load(D/f'{f}_{k}_rank.npz') for k in ('shape','motion','lstm') if (D/f'{f}_{k}_rank.npz').exists()]
    assert all(np.array_equal(x['val'],val) for x in ranks)
    methods={'density':('old',rec['historical']),'aligned':('corrected',rec['corrected']),'mixed':('mix',rec['mix']),'retrained':('trained',rec['trained']),'ensemble':('mix',rec['ensemble_aligned'])}
    for count in range(2,len(ranks)+1):
        # The second ('stress') view of the rankers in this directory uses a realigned, unperturbed clip.
        z=(2*fam['aligned']+sum(x['stress'] for x in ranks[:count]))/(count+2)
        previous=.5*(z+fam['tuple_aligned'])
        for mix in (True,False):
            key=('core' if mix else 'core_geometry') if count==2 else ('fusion' if mix else 'geometry')
            name='mix' if mix else 'corrected'
            methods[key]=(name,.5*(previous+rec[name]))
    if f=='test':
        for k,(x,z) in methods.items():
            if k in ('core_geometry','density'):continue
            actual=pd.read_csv(pose/f'submission_pose_{k}.csv',dtype=str,keep_default_na=False)
            assert actual[actual.task_type=='translation'].prediction.tolist()==text[x]
            assert actual[actual.task_type=='recognition'].prediction.tolist()==[inv[j] for j in z.argmax(1)],k
        print('Seven export recipes verified')
        continue
    refs=a.iloc[splits[f][1]]
    bank=b.iloc[val]
    solution=pd.DataFrame({'sequence_id':refs.sequence_id.tolist()+bank.sequence_id.tolist(),'task_type':['translation']*len(refs)+['recognition']*len(bank),'prediction':refs.phrase.tolist()+bank.sign.tolist()})
    res[f]={}
    rng=np.random.default_rng(4867+i)
    w1=rng.multinomial(len(refs),np.ones(len(refs))/len(refs),size=2000)
    w2=rng.multinomial(len(val),np.ones(len(val))/len(val),size=2000)
    delta=[]
    for k,(x,z) in methods.items():
        p=z.argmax(1)
        sub=solution.copy()
        sub['prediction']=text[x]+[inv[j] for j in p]
        m=s.metric.compute_components(solution,sub)
        res[f][k]={h:m[h] for h in ['t1','t2','final']}
        if k in ('density','core'):
            delta.append(.5*(text_draws(text[x],refs.phrase.tolist(),w1)+np.concatenate([rec_draws(p,s.labels[val],w) for w in np.array_split(w2,8)])))
        oldname={'density':'original_density','aligned':'frozen_aligned','retrained':'retrained','mixed':'mix','ensemble':'ensemble'}.get(k)
        if oldname:assert np.isclose(m['final'],pair[f][oldname]['final'])
    draws[f]=delta[1]-delta[0]
    print(f,{k:round(r['final'],5) for k,r in res[f].items()})
intervals={k:interval(np.mean([draws[f] for f in fs],axis=0)) for k,fs in [('all',folds),('later',folds[2:]),('retro',['retro'])]}
print('Core minus density',intervals)
(D/'clean.json').write_text(json.dumps(dict(folds=res,intervals=intervals),indent=2))
