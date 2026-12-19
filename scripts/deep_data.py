"""Regenerate denser motion with explicit visibility and a second movement-based timeline."""
from pathlib import Path
import os,time,json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from aida_nsl.data.preprocessing import load_aida_npz, filter_to_80, interpolate_nans, normalize_body_frame
from stream_data import DATA,ROOT,OLD,Ledger,digest,norm,tables,load_aida_tables
from finals_benchmark import Benchmark
OUT=ROOT/os.environ.get('DEEP_RUN','deep_study')
PREV=ROOT/'transfer_lab'
LOG=Ledger(OUT)
FOLDS=['fold'+str(i) for i in range(5)]
GROUPS=['group'+str(i) for i in range(5)]
def suite():
    obj=Benchmark(LOG)
    obj.splits['test']=np.arange(len(obj.train)),np.arange(len(obj.train),len(obj.train)+124)
    return obj

def extract(path,n):
    x=filter_to_80(load_aida_npz(DATA/path))
    vis=np.isfinite(x[:,[21,0],0])
    ids=np.flatnonzero(vis.any(1))
    if len(ids)>3:
        x=x[ids[0]:ids[-1]+1];vis=vis[ids[0]:ids[-1]+1]
    x=gaussian_filter1d(normalize_body_frame(*interpolate_nans(x)),1.15,axis=0)
    blocks=[];energy=[]
    for j,(start,pose) in enumerate([(21,77),(0,76)]):
        hand=x[:,start:start+21].copy()
        present=vis[:,j]
        local=hand[:,1:]-hand[:,:1]
        size=np.linalg.norm(local[:,8],axis=1)
        scale=max(.04,np.median(size[present])) if present.any() else 1.
        local/=scale
        local[:,:,2]*=.65
        fingers=local.reshape(len(x),5,4,3)
        bone=np.diff(fingers,axis=2)
        bone/=np.maximum(.035,np.linalg.norm(bone,axis=-1,keepdims=True))
        tips=fingers[:,:,-1]
        a,b=np.triu_indices(5,1)
        bend=(bone[:,:,1:]*bone[:,:,:-1]).sum(-1)
        shape=np.concatenate([np.linalg.norm(tips[:,a]-tips[:,b],axis=2),
                 np.linalg.norm(tips,axis=2),np.linalg.norm(tips-fingers[:,:,0],axis=2)],1)
        # Interpolated finger shapes fade during gaps. Pose wrist remains as a trajectory fallback.
        reliability=gaussian_filter1d(present.astype('f'),2.0)
        wrist=hand[:,0,:2]*reliability[:,None]+x[:,pose,:2]*(1-reliability[:,None])
        articulation=np.concatenate([local.reshape(len(x),60),bone.reshape(len(x),45),shape,bend.reshape(len(x),10)],1)
        body=np.concatenate([wrist,wrist-x[:,62,:2],x[:,pose,:2],x[:,pose-2,:2],reliability[:,None]],1)
        blocks.extend([articulation*reliability[:,None],body])
        w=np.linalg.norm(np.diff(wrist,axis=0,prepend=wrist[:1]),axis=1)
        s=np.mean(np.abs(np.diff(articulation,axis=0,prepend=articulation[:1])),1)
        energy.append(w+.65*s*reliability)
    lips=x[:,42:62,:2]
    lips=(lips-lips.mean(1,keepdims=True))/np.maximum(.10,np.linalg.norm(x[:,64,:2]-x[:,65,:2],axis=1)[:,None,None])
    blocks.append((lips-lips.mean(0)).reshape(len(x),40))
    z=np.concatenate(blocks,1).clip(-4,4)
    e=gaussian_filter1d(np.maximum(*energy),2.)
    e=np.minimum(e,max(.001,np.quantile(e,.95)))
    phase=np.cumsum(e+.65*e.mean()+.0001);phase-=phase[0];phase/=max(.000001,phase[-1])
    grid=np.linspace(0,1,n)
    def sample(src):
        v=np.interp(grid,src,np.arange(len(z)))
        i=v.astype(int)
        return z[i]+(z[np.minimum(i+1,len(z)-1)]-z[i])*(v-i)[:,None]
    linear=np.linspace(0,1,len(x))
    feat=np.r_[len(x),e.sum(),e.mean(),e.std(),np.quantile(e,[.1,.5,.9]),vis.mean(0),vis.all(1).mean()]
    return sample(linear).astype('f'),sample(phase).astype('f'),feat

def data(task):
    file=OUT/f'{task}_motion.npz'
    a,b,test,_=load_aida_tables(DATA)
    frame=pd.concat([a if task=='T1' else b,test[test.task_type==('translation' if task=='T1' else 'recognition')]],ignore_index=True)
    ids=frame.sequence_id.to_numpy(dtype=str)
    if not file.exists():
        n=96 if task=='T1' else 48
        arrays=[]
        for j,p in enumerate(frame.path):
            arrays.append(extract(p,n))
            if j%250==0:print(task,j,flush=True)
        x,y,feat=map(np.stack,zip(*arrays))
        assert x.shape==(len(frame),n,328) and np.isfinite(x).all() and np.isfinite(y).all()
        np.savez(file,x=x,motion=y,info=feat,ids=ids)
        LOG.add('features',task=task,shape=x.shape,sha256=digest(file),source=digest(__file__))
    obj=np.load(file)
    assert np.array_equal(obj['ids'],ids) and np.array_equal(ids,np.load(OLD/f'{task}_inputs.npz')['ids'])
    return obj
if __name__=='__main__':
    for t in ['T1','T2']:data(t)
