from deep_compare import rec_draws,text_draws
from deep_decode import compute_track1_metrics, DATA
from pathlib import Path
import numpy as np,json,pandas as pd
R=Path('outputs/finals');B=R/'benchmarks';W=B/'warp_study'
a=pd.read_csv(R/'data/final-public/train_t1.csv')
table={}
def put(k,values):
 table.setdefault(k,[]).append(values)
for i in range(5):
 f='fold'+str(i)
 z=np.load(W/f'{f}_signs.npz'); y=z['labels']
 rng=np.random.default_rng(4719+i)
 w=np.vstack([np.ones(len(y),int),rng.multinomial(len(y),np.ones(len(y))/len(y),size=2000)])
 for view in ('clean','stress'):
  d=[np.load(W/f'T2_{f}_trim_{seed}.npz') for seed in (943,287)]
  for kind in ('sync','dtw'):
   x=[m[view+'_'+kind] for m in d]
   for key,val in zip(('943','287','both'),x+[np.mean(x,0)]):
    p=val.argmax(1)
    if key=='both' and kind=='dtw':assert np.array_equal(p,z[view+'_trim_dtw'])
    put(view+kind+key,rec_draws(p,y,w))
 if i==0:
  import inspect
  print(inspect.signature(text_draws))
for k,v in table.items():print(k,np.round(np.array(v)[:,0],5),np.mean(v,0)[0])
for view in ('clean','stress'):
 for alt in ['syncboth','dtw943','dtw287']:
  d=np.array(table[view+'dtwboth'])-np.array(table[view+alt])
  print(view,alt,d.mean(0)[0],np.quantile(d.mean(0)[1:],[.025,.975]),(d[:,0]>0).sum())
np.savez('/tmp/cross_ablation.npz',**table)
for i in range(5):
 f='fold'+str(i)
 refs=a.iloc[np.load(B/'pose_study'/f'{f}_duration.npz')['val']].phrase.tolist()
 rng=np.random.default_rng(4780+i);n=len(refs)
 w=np.vstack([np.ones(n,int),rng.multinomial(n,np.ones(n)/n,size=2000)])
 for q,prefix,view in [('deep_study','t1',''),('hold_study','words','clean'),('warp_study','words','clean')]:
  data=json.loads((B/q/f'{f}_{prefix}.json').read_text())
  if view:data=data[view]
  for key,pred in data.items():put(key,text_draws(pred,refs,w))
for k,j in [('length_search','direct'),('length_search','forest'),('direct','previous'),('crop','half'),('crop','crop_only'),('trim','baseline'),('warp','trim'),('crop','length_search')]:
 dif=np.array(table[k])-np.array(table[j]); d=dif.mean(0)
 print(k,j,d[0],np.quantile(d[1:],[.025,.975]),sum(dif[:,0]>0))
out={}
for k,v in table.items():
 out[k]=np.array(v)[:,0].tolist()
(R/'study_guide/technical/ablation.json').write_text(json.dumps(out,indent=2))
