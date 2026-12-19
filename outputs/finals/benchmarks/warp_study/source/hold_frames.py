"""Inspect low motion after the existing visibility crop. Keep context and interior pauses."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from pose_raw import BASE
from pose_views import level,simulate,encode
import json
P=BASE.parent/'pose_study'
D=BASE.parent/'hold_study'
D.mkdir(exist_ok=True)
def bounds(x):
    seen=np.isfinite(x[:,[0,21],0])
    ids=np.flatnonzero(seen.any(1))
    a,b=(int(ids[0]),int(ids[-1])+1) if len(ids)>3 else (0,len(x))
    y=x[a:b]
    width=max(.05,np.nanmedian(np.linalg.norm(y[:,72,:2]-y[:,73,:2],axis=1)))
    energy=[]
    for j,w in enumerate([0,21]):
        k=np.flatnonzero(seen[a:b,j])
        if len(k)<5:continue
        hand=y[k][:,w+np.array([0,4,8,12,16,20]),:2]-y[k,72:74,:2].mean(1,keepdims=True)
        pts=np.stack([np.interp(np.arange(len(y)),k,z) for z in hand.reshape(len(k),-1).T],1)
        delta=np.gradient(gaussian_filter1d(pts,2,axis=0),axis=0)
        energy.append(np.sqrt((delta**2).mean(1))/width)
    l=r=0
    if energy and len(y)>=25:
        e=np.max(energy,0)
        peak=np.quantile(e,.9)
        active=np.flatnonzero(e>max(.004,peak*.23))
        if peak>.012 and len(active)>3:
            l=int(active[0]);r=len(y)-1-int(active[-1])
    keep=lambda n:min(len(y)//5,max(0,n-3)) if n>=6 else 0
    return a,len(x)-b,l,r,keep(l),keep(r)
def run(task):
    d=np.load(P/f'{task}_raw.npz')
    x,ix=d['x'],d['offsets']
    train=len(ix)-1-(50 if task=='T1' else 124)
    cache=np.load(P/f'{task}_level.npz')
    assert np.array_equal(cache['ids'],d['ids'])
    rows=[];out={}
    for view in ['clean','stress']:
        z=cache[view].copy()
        for i,(a,b) in enumerate(zip(ix,ix[1:])):
            clip=x[a:b]
            if view=='stress' and i<train:clip=simulate(clip,430000+i)
            y=level(clip)
            l,r,h,t,u,v=bounds(y)
            if view=='clean':rows.append([len(y),l,r,h,t,u,v])
            if u+v:z[i]=encode(y[l+u:len(y)-r-v],z.shape[2],'level')[:2]
        out[view]=z
        if view=='clean':
            for key,items in [('train',rows[:train]),('test',rows[train:])]:
                n,l,r,h,t,u,v=np.array(items).T
                print(task,key,len(n),'no hand edges',int(((l+r)>0).sum()),'start/end/either >=6',int((h>=6).sum()),int((t>=6).sum()),int(((u+v)>0).sum()),'removed %',100*(u+v).sum()/(n-l-r).sum(),'median frames',np.median((u+v)[u+v>0]),flush=True)
    np.savez(D/f'{task}_trim.npz',ids=d['ids'],bounds=rows,**out)
if __name__=='__main__':
    for task in ['T1','T2']:run(task)
