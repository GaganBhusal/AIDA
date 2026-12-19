"""Replay the best earlier translation + recognition pairs with the identical held-out shift."""
import os
os.environ['POSE_RUN']='review_1628'
from pose_raw import OUT as d,BASE as deep,FOLDS,suite
from deep_rec import Dense,infer
from transfer_data import metrics
import torch,numpy as np,json
s=suite()
pose=d.parent/'pose_study'
previous=json.loads((deep/'audit.json').read_text())['scores']
pair=json.loads((pose/'paired.json').read_text())['folds']
raw=np.load(deep/'T2_motion.npz')
lev=np.load(pose/'T2_level.npz')
assert np.array_equal(raw['ids'],lev['ids'])
base=np.stack([raw['x'],raw['motion']],axis=1)[...,:288]
bad=lev['uncorrected'][...,:288]
out={}
for f in FOLDS+['retro']:
    t,v=s.splits[f]
    fam=np.load(pose/f'{f}_families.npz')
    assert np.array_equal(fam['val'],v) and np.array_equal(fam['train'],t)
    ranks=[np.load(pose/f'{f}_{k}_rank.npz') for k in ('shape','motion','lstm') if (pose/f'{f}_{k}_rank.npz').exists()]
    x=torch.tensor(np.concatenate([base,bad[v]],0))
    idx=np.r_[v,np.arange(len(base),len(x))]
    scores=[]
    for seed in (943,287):
        name=deep/f'R_{f}_restore_{seed}'
        ck=torch.load(name.with_suffix('.pt'),map_location='cpu',weights_only=False)
        assert np.array_equal(ck['bank'],t) and np.array_equal(ck['val'],v)
        model=Dense()
        model.load_state_dict(ck['model'])
        z=((x-ck['mu'])/ck['sd']).clamp(-5,5)
        pred,_=infer(model,z[:,0],z[:,1],t,idx,s.labels)
        assert np.array_equal(pred[:len(v)].argmax(1),np.load(name.with_suffix('.npz'))['scores'].argmax(1))
        scores.append(pred)
    normal,damaged=np.split(np.mean(scores,0),2)
    out[f]={}
    for n,key in [(2,'previous'),(3,'complete')]:
        if n>len(ranks):continue
        for tag,den in [('clean',normal),('damaged',damaged)]:
            early=(2*fam[tag]+sum(a[tag] for a in ranks[:n]))/(2+n)
            prev=.5*(early+fam['tuple_'+tag])
            for k,p in [('length',prev),('joint',.5*(prev+den))]:
                metric=metrics(s,v,p)['score']
                t1=pair[f]['original_density' if tag=='clean' else 'density_damaged']['t1']
                val=(metric+t1)*.5
                if tag=='clean':
                    query='length_search+'+(key if k=='length' else ('blend' if n==2 else 'complete_blend'))
                    assert np.isclose(val,previous[f][query]),(f,k,query,val,previous[f][query])
                out[f][k+str(n)+tag]=val
    print(f,out[f])
(d/'extra.json').write_text(json.dumps(out,indent=2))
