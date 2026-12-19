"""Run from the AIDA root with PYTHONPATH=src:scripts. Only aggregate results leave this script."""
from pathlib import Path
from stream_data import tables
from aida_nsl.training.metrics import load_official_metric_module
import numpy as np,pandas as pd,json,hashlib
root=Path('outputs/finals'); B=root/'benchmarks'; D=root/'study_guide'; W=B/'warp_study'
read=lambda f:json.loads(f.read_text())
cross=read(W/'cross.json')
csv=lambda p:pd.read_csv(p,dtype=str,keep_default_na=False)
sub=csv(W/'submission_cross.csv'); mask=sub.task_type=='translation'
assert sub[mask].equals(csv(B/'hold_study/submission_crop_dtw_only.csv')[mask])
assert sub[~mask].equals(csv(W/'submission_trim_dtw.csv')[~mask])
assert hashlib.sha256((W/'submission_cross.csv').read_bytes()).hexdigest()==cross['sha256']
a,b,_,sp,_=tables()
data=root/'data/final-public'
metric=load_official_metric_module(data)
labels={v:k for k,v in read(data/'sign_to_prediction_index_map.json').items()}
rows={}
for view in ['clean','stress']:
 rows[view]={}
 for fold in [f'fold{i}' for i in range(5)]+['retro']:
  tx=a.iloc[sp[fold][1]]
  idx=np.load(W/f'T2_{fold}_trim_943.npz')['val']
  rec=b.iloc[idx]
  z=np.load(W/f'{fold}_signs.npz')
  assert np.array_equal(z['labels'],rec.label_id)
  pred=read(W/f'{fold}_words.json')[view]['baseline']
  orig=pd.DataFrame(dict(sequence_id=tx.sequence_id.tolist()+rec.sequence_id.tolist(),task_type=['translation']*len(tx)+['recognition']*len(rec),prediction=tx.phrase.tolist()+rec.sign.tolist()))
  new=orig.copy();new.prediction=pred+[labels[i] for i in z[view+'_trim_dtw']]
  comp=metric.compute_components(orig,new)
  assert np.allclose([comp[k] for k in ('t1','t2','final')],cross[view]['folds'][fold])
  rows[view][fold]={k:float(v) for k,v in comp.items()}
print(a.shape,b.shape,b.sign.nunique(),a.participant_id.value_counts().tolist(),b.participant_id.value_counts().tolist())
for v in rows:print(v, pd.DataFrame(list(rows[v].values())[:5]).mean().to_dict())
print('replay',rows['clean']['retro'])
(D/'appendix/cross_components.json').write_text(json.dumps(rows,indent=2))
