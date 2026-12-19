"""Paired motion-trimmed runs. Exact band-limited DTW over six learned intervals."""
import sys
import numpy as np
import torch
from torch.nn import functional as F
from hold_frames import D
from pose_raw import OUT,LOG,BASE,digest,suite,tables
from pose_train import train_text,train_rec,checkpoint,DEV
from pose_eval import cases

def paths(n=6,band=1):
    # Enumerate the same weighted paths as hold_predict.distance. Selecting the
    # minimum of linear costs propagates gradients through the selected path.
    out=[]
    def walk(i,j,m):
        if i==j==n-1:
            out.append(m);return
        for u,v in [(1,1),(0,1),(1,0)]:
            a,b=i+u,j+v
            if max(a,b)<n and abs(a-b)<=band:
                z=m.copy();z[a,b]=u+v;walk(a,b,z)
    m=np.zeros((n,n),np.float32);m[0,0]=2
    walk(0,0,m)
    return np.stack(out).reshape(-1,n*n).T.copy()/(2*n)

def dtw_loss(x,y,labels,weights):
    def pool(t):
        return F.normalize(t.reshape(len(t),6,-1,t.shape[-1]).mean(2),dim=-1)
    a,b=pool(x),pool(y)
    costs=1-torch.einsum('aid,bjd->abij',a,b).flatten(2)
    # Only one path per pair needs to participate in backpropagation.
    with torch.no_grad():
        winner=(costs@weights).argmin(-1)
    logits=-(costs*weights.T[winner]).sum(-1)/.08
    targets=(labels[:,None]==labels[None,:]).float()
    targets=targets/targets.sum(-1,keepdim=True)
    return .5*(F.cross_entropy(logits,targets)+F.cross_entropy(logits.T,targets))

def run(task):
    assert OUT.name=='warp_study' and DEV=='cuda'
    weights=torch.tensor(paths(),device=DEV)
    def data(t,c):
        with np.load(D/f'{t}_trim.npz') as z:
            assert np.array_equal(z['ids'],np.load(BASE/f'{t}_motion.npz')['ids'])
            return torch.tensor(z['clean'][...,:c],device=DEV)
    if task=='T1':
        args=(data('T1',328),None,data('T2',328)[:,0],np.load(BASE/'T1_motion.npz')['info'][:,0])
        fit,meta=train_text,tables()
    else:
        args=(data('T2',288),torch.tensor(np.load(OUT/'aug.npy')[...,:288],device=DEV))
        fit,meta=train_rec,suite()
    LOG.add('protocol',track=task,paths=weights.shape[1],coefficient=.4,every=4,source=digest(__file__))
    for f,seed in cases(task,'confirm'):
        for arm in ['trim','warp']:
            if checkpoint(task,f,arm,seed).exists():continue
            def aux(step,x,y,labels):
                loss=dtw_loss(x,y,labels,weights)
                if step==4 or step%100==0 or step==1348:
                    LOG.add('dtw',track=task,split=f,seed=seed,step=step,value=loss.item())
                return .4*loss
            fit(meta,arm,f,seed,*args,alignment=aux if arm=='warp' else None)

if __name__=='__main__':run(sys.argv[1])
