"""Build label-free local motion distances and train fold-local word spotting models."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from transfer_data import OUT,OLD,DATA,tables,log,digest,norm

def sample(x,centers,width):
    # Soft word boundaries. Four consecutive bins per window, each averaged over three samples.
    grid=(centers[...,None]+width[...,None]*(torch.arange(12,device=x.device)+.5-6)/12).clamp(0,1)
    idx=grid*(x.size(1)-1)
    lo=idx.long()
    batch=torch.arange(len(x),device=x.device)[:,None,None]
    vals=torch.lerp(x[batch,lo],x[batch,(lo+1).clamp_max(x.size(1)-1)],(idx-lo).unsqueeze(-1))
    return vals.view(len(x),-1,4,3,x.size(-1)).mean(3)

def blocks(x):
    # Separate relative hand poses from position, direction, articulation and mouth activity.
    return [x[...,20:80],x[...,80:125],x[...,125:145],x[...,12:20],x[...,205-12:253],
            x[...,:12],x[...,358:361],x[...,361:],x[...,12:14]-x[...,12:14].mean(-2,keepdim=True)]

@torch.no_grad()
def distances(source,bank,reference_centers,reference_width,tag):
    file=OUT/f'{tag}_cues.npz'
    if file.exists():return
    device=source.device
    ref=sample(bank,reference_centers,reference_width)
    starts=torch.linspace(0,1,17,device=device)
    lengths=torch.tensor([.12,.22,.36,.55],device=device)
    center=(lengths[:,None]/2+(1-lengths[:,None])*starts).flatten()
    width=lengths.repeat_interleave(len(starts))
    data=[]
    for start in range(0,len(source),12):
        clip=source[start:start+12]
        query=sample(clip,center[None,:],width[None,:])
        views=[]
        for x,y in zip(blocks(query),blocks(ref)):
            a=x.flatten(2)
            b=y.flatten(2).squeeze(1)
            d=((a*a).sum(2,keepdims=True)+(b*b).sum(1)[None,None,:]-2*(a@b.T)).clamp_min(0).sqrt()
            # Independent reference normalization over possible locations within each query.
            mu=d.mean(1,keepdim=True)
            views.append((d, d/(mu+.005)))
        fused=torch.stack([r for d,r in views[:4]]+[views[5][1]],-1).mean(-1)
        best=fused.argmin(1)
        idx=torch.arange(len(clip),device=device)[:,None]
        j=torch.arange(len(bank),device=device)[None,:]
        summary=[]
        for d,r in views:
            summary.extend([d.amin(1),r.amin(1),d[idx,best,j],r[idx,best,j],d.mean(1)])
        summary.extend([fused.amin(1),center[best],width[best]])
        data.append(torch.stack(summary,-1).cpu().numpy().astype('float16'))
    z=np.concatenate(data)
    assert np.isfinite(z).all()
    np.savez(file,x=z)
    log.add('distances',source=tag,shape=z.shape,sha256=digest(file))
    print(tag,z.shape,flush=True)

def prepare():
    a,b,frame,splits,former=tables()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x=np.load(OLD/'T1_inputs.npz');y=np.load(OLD/'T2_inputs.npz')
    assert np.array_equal(x['ids'][:len(a)],a.sequence_id.to_numpy(dtype=str))
    assert np.array_equal(y['ids'][:len(b)],b.sequence_id.to_numpy(dtype=str))
    t=torch.tensor(x['x'],device=device)
    r=torch.tensor(y['x'][:len(b)],device=device)
    distances(t,r,torch.full((len(r),1),.5,device=device),torch.full((len(r),1),.77,device=device),'isolated')
    parent,center,width=[],[],[]
    for i,text in enumerate(a.phrase):
        words=norm(text).split()
        for j,w in enumerate(words):
            parent.append(i);center.append((j+.5)/len(words));width.append(1.2/len(words))
    distances(t,t[parent],torch.tensor(center,device=device)[:,None],torch.tensor(width,device=device)[:,None],'context')

def pair_model(z,train,valid,bank,words,targets,parent,mode):
    # A reference clip is never paired with itself. Feature fitting sees only training queries and sources.
    rng=np.random.default_rng(381)
    labels=np.array([[w in targets[i] for w in words] for i in train])
    allowed=train[:,None]!=parent[None,:]
    labels &= allowed
    signals=z[train[:,None],bank[None,:],45].astype('f')
    signals[~allowed]=100
    use=labels.copy()
    for i in range(len(train)):
        use[i,rng.choice(len(bank),min(160,len(bank)),replace=False)]=True
        use[i,np.argsort(signals[i])[:60]]=True
    ix,j=np.where(use&allowed)
    def inputs(a,b):
        features=z[a,bank[b]].astype('f')
        return features[..., :46]
    clf=HistGradientBoostingClassifier(max_iter=95,max_leaf_nodes=7,learning_rate=.08,
                l2_regularization=2.,min_samples_leaf=24,early_stopping=False,random_state=42)
    y=labels[ix,j]
    clf.fit(inputs(train[ix],j),y,sample_weight=np.where(y,6.,1.))
    log.add('fit_spot',source=mode,positives=int(y.sum()),pairs=len(y),queries=len(train),references=len(bank))
    scores=[]
    for chunk in np.array_split(valid,max(1,len(valid)//20)):
        x=inputs(chunk[:,None],np.arange(len(bank))[None,:])
        scores.append(clf.decision_function(x.reshape(-1,x.shape[-1])).reshape(x.shape[:2]))
    return np.concatenate(scores)

def fit_spot():
    a,b,frame,splits,former=tables()
    targets=[norm(p).split() for p in a.phrase]
    for mode in ['isolated','context']:
        z=np.load(OUT/f'{mode}_cues.npz')['x']
        if mode=='isolated':
            parent=np.full(len(b),-1)
            labels=b.sign.map(norm).to_numpy()
        else:
            parent=np.array([i for i,s in enumerate(targets) for _ in s])
            labels=np.array([w for s in targets for w in s])
        for f,(train,val) in splits.items():
            path=OUT/f'{f}_{mode}_spot.npz'
            if path.exists():continue
            valid=np.arange(len(a),len(z)) if f=='test' else val
            bank=(former if f=='retro' else np.arange(len(b))) if mode=='isolated' else np.flatnonzero(np.isin(parent,train))
            words=labels[bank]
            scores=pair_model(z,train,valid,bank,words,targets,parent[bank],mode)
            loc=z[valid[:,None],bank[None,:],46].astype('f')
            unique,inverse=np.unique(words.astype(str),return_inverse=True)
            def collapse(v):
                out=np.full((len(valid),len(unique)),-np.inf)
                np.maximum.at(out.T,inverse,v.T)
                return out
            agg=collapse(scores)
            pos=collapse(np.where(scores==agg[:,inverse],loc,-np.inf))
            assert np.isfinite(agg).all() and np.isfinite(pos).all()
            np.savez(path,words=unique,score=agg,pos=pos,fit=train,valid=val,bank=bank)
            log.add('spot',split=f,model=mode,sha256=digest(path))
            if f=='test':continue
            truth=np.array([[w in targets[i] for w in unique] for i in valid])
            ranks=np.argsort(-agg,axis=1)
            stats={'available':int(truth.sum())}
            for k in [1,5,20]:
                stats['hits'+str(k)]=int(np.take_along_axis(truth,ranks[:,:k],1).sum())
            print(mode,f,stats,flush=True)
            log.add('spot_metrics',split=f,model=mode,**stats)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','fit'])
    if parser.parse_args().stage=='prepare':prepare()
    else:fit_spot()
