from pathlib import Path
import json, numpy as np, pandas as pd
from scipy.special import softmax
from deep_decode import norm,vote,best_path
from collections import Counter
R=Path('outputs/finals');B=R/'benchmarks';P=B/'pose_study';D=B/'hold_study';W=B/'warp_study'
a=pd.read_csv(R/'data/final-public/train_t1.csv');b=pd.read_csv(R/'data/final-public/train_t2.csv')
read=lambda p:json.loads(p.read_text())
print(b.participant_id.value_counts().tolist(),a.phrase.str.split().str.len().describe(),b.sign.value_counts().value_counts())
for f in ['fold0','fold1','fold2','fold3','fold4','test']:
 prior=np.load(P/f'{f}_duration.npz')
 edges=Counter()
 for t in a.iloc[prior['fit']].phrase:
  w=norm(t).split();edges.update(zip(['']+w,w))
 vs=[];ix=[];pr=[]
 for arm in ['old','level']:
  for seed in [943,287]:
   u=np.load(P/f'T1_{f}_{arm}_{seed}.npz')
   vs.append(u['words']);e=u['estimate']
   d=u if arm=='old' else np.load(D/f'T1_{f}.npz')
   k='aligned' if arm=='old' else str(seed)+'_trim'
   ix.append(d[k+'_token']);pr.append(softmax(d[k+'_logits'],axis=-1)*(.5 if arm=='old' else 1.5))
 pred=read(W/f'{f}_words.json')['clean']['baseline']
 for i,m in enumerate(prior['clean']):
  scores=[];paths=[]
  for k in range(2,12):
   v=vote(vs,[x[i,k-2] for x in ix],[x[i,k-2] for x in pr],k)
   conf=np.mean([np.log(max(d.values())) for d in v])
   scores.append(conf+.48*np.log(.02+m[k-2])-.08*abs(k-round(float(e[i]))))
   paths.append(best_path(v,edges,.55))
   if f=='fold0' and i==47 and k in [2,3,4]:print(k,e[i],m[k-2],conf,scores[-1],paths[-1],[d.most_common(2) for d in v])
  assert pred[i]==paths[np.argmax(scores)]
 if f=='fold0':print(a.iloc[prior['val'][47]].phrase)
 print(f,len(vs[0]),len(pred))
 y=np.mean([np.load(W/f'T2_{f}_trim_{s}.npz')['clean_dtw'] for s in [943,287]],0)
 z=np.load(W/f'{f}_signs.npz')
 assert np.array_equal(y.argmax(1),z['clean_trim_dtw'])
 if f=='fold4':
  labels={v:k for k,v in read(R/'data/final-public/sign_to_prediction_index_map.json').items()}
  for row in [np.load(W/f'T2_{f}_trim_{s}.npz')['clean_dtw'][78] for s in [943,287]]+[y[78]]:
   print([(labels[j],round(float(row[j]),4)) for j in np.argsort(-row)[:4]])
