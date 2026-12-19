"""Aggregate data audit and shared indexing. Identities are used only for evaluation splits."""
from pathlib import Path
from collections import Counter
import json,os,hashlib
import numpy as np
import pandas as pd
from stream_data import DATA,ROOT,OLD,Ledger,digest,norm,tables,load_aida_tables
from finals_benchmark import Benchmark,ALL,DEST
from sign_lab import PRIOR
from aida_nsl.data.preprocessing import load_aida_npz,filter_to_80
OUT=ROOT/os.getenv('TRANSFER_RUN','transfer_lab')
STREAM=ROOT/'stream_lab'
log=Ledger(OUT)
def rec():
    s=Benchmark(log)
    s.splits['test']=np.arange(len(s.train)),np.arange(len(s.train),len(s.train)+124)
    return s

def baseline(f,valid):
    d=np.load(DEST/f'{f}_dual.npz')
    t=np.load(PRIOR/f'{f}_DilatedTCN_all_s2026.npz')
    r=np.load(OLD/f'recognizers/{f}_regional_42.npz')
    assert np.array_equal(t['valid'],valid) and np.array_equal(r['valid'],valid)
    core=d['shape']+d['motion']+t['scores']+r['scores']
    actual=core if 'three_way' not in d else d['three_way']+t['scores']+r['scores']
    return core,actual

def metrics(s,valid,z):
    y=s.labels[valid]
    rank=1+(z>z[np.arange(len(y)),y,None]).sum(1)
    p=z.argmax(1)
    acc=s.metric._accuracy(p.tolist(),y.tolist())
    f1=s.metric._macro_f1(p.tolist(),y.tolist())
    return dict(n=len(y),correct=int((p==y).sum()),acc=acc,f1=f1,score=acc*.4+f1*.6,
                top5=float((rank<=5).mean()),top20=float((rank<=20).mean()),median_rank=float(np.median(rank)))

def describe():
    a,b,test,mapping=load_aida_tables(DATA)
    s=rec()
    result={'shots':dict(Counter(map(int,b.label_id.value_counts()))),'recognition':{},'landmarks':{}}
    for f,(fit,v) in s.splits.items():
        if f=='test':continue
        core,z=baseline(f,v)
        same=np.array([((b.label_id.iloc[fit]==b.label_id[i])&(b.participant_id.iloc[fit]==b.participant_id[i])).any() for i in v])
        result['recognition'][f]={k:metrics(s,v[ix],z[ix]) for k,ix in [('same',same),('cross',~same),('all',np.ones(len(v),bool))] if ix.any()}
        print(f,result['recognition'][f],flush=True)
    for task,df in [('translation',a),('recognition',b)]:
        subset=test[test.task_type==task]
        frame=pd.concat([df,subset],ignore_index=True)
        path=OUT/f'{task}_quality.npz'
        if not path.exists():
            rows=[]
            for p in frame.path:
                x=filter_to_80(load_aida_npz(DATA/p))
                vis=np.isfinite(x[:,[0,21],0])
                active=np.flatnonzero(vis.any(1))
                lo,hi=(active[0],active[-1]+1) if len(active)>3 else (0,len(x))
                v=vis[lo:hi]
                rows.append([len(x),hi-lo,1-v.any(1).mean(),v.all(1).mean(),*v.mean(0),
                             np.isfinite(x[lo:hi,42,0]).mean(),np.isfinite(x[lo:hi,72,0]).mean()])
            np.savez(path,x=np.array(rows),ids=frame.sequence_id.to_numpy(dtype=str))
        raw=np.load(path)
        assert np.array_equal(raw['ids'],frame.sequence_id.to_numpy(dtype=str))
        values=raw['x']
        for label,inds in [('train',np.arange(len(df))),('test',np.arange(len(df),len(frame)))]:
            z=values[inds]
            names=['frames','active_span','no_hands','both_hands','left','right','lips','shoulder']
            stats={k:np.quantile(col,[.1,.5,.9]).round(4).tolist() for k,col in zip(names,z.T)}
            stats['absent_hand']=int((z[:,4:6].min(1)==0).sum())
            result['landmarks'][task+'_'+label]=stats
            print(task,label,stats,flush=True)
        if task=='translation':
            y=df.phrase.str.split().str.len().to_numpy()
            result['length_corr']=float(np.corrcoef(values[:len(df),1],y)[0,1])
            result['lengths']=dict(Counter(map(int,y)))
    (OUT/'population.json').write_text(json.dumps(result,indent=2))
    log.add('population',sha256=digest(OUT/'population.json'))
if __name__=='__main__':
    describe()
