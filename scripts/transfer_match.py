"""Compare global and local few-shot action matching with controlled style interventions."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transfer_data import OUT,OLD,log,rec,metrics,baseline,digest,ALL
from finals_encoder_sweep import augment,TemporalBlock
from score_finals_alignment import relative

MODES=['global','tuples','style','drop','full','right','erase','erase_style']
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def style_mix(h):
    # Apply a partial change of mean and scale from another recording in the training batch.
    b=len(h)
    mix=torch.rand(b,1,1,device=h.device)*.55
    mix=mix*(torch.rand_like(mix)<.6)
    other=torch.randperm(b,device=h.device)
    mean=h.detach().mean(1,keepdim=True)
    sd=(h.detach().var(1,keepdim=True,unbiased=False)+1.e-4).sqrt()
    return h+mix*((h-mean)*((sd[other]/sd).clamp(.5,2.)-1)+mean[other]-mean)

def missing(x):
    b,t,c=x.shape
    start=torch.randint(0,t-3,(b,1,1),device=x.device)
    row=torch.arange(t,device=x.device)[None,:,None]
    col=torch.arange(c,device=x.device)[None,None,:]
    hand=torch.rand(b,1,1,device=x.device)
    mask=((col>=12)&(col<185)&(hand<.27))|((col>=185)&(col<358)&(hand>.54))
    # Interpolate an entire short hand gap, keeping the rest of the body available.
    idx=torch.arange(b,device=x.device)
    left=x[idx,(start.flatten()-1).clamp_min(0)][:,None]
    right=x[idx,start.flatten()+3][:,None]
    gap=torch.lerp(left,right,((row-start+1)/4).clamp(0,1))
    return torch.where(mask&(row>=start)&(row<start+3),gap,x)

def without_left(x):
    # Upper-body coordinates in the extractor are L elbow, R elbow, L wrist, R wrist.
    out=x.clone()
    out[:,:,[0,1,4,5,8,10]]=0
    out[:,:,185:]=0
    return out

class TupleNet(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.hand=nn.Sequential(nn.Linear(173,48),nn.LayerNorm(48),nn.GELU())
        self.torso=nn.Sequential(nn.Linear(31,32),nn.LayerNorm(32),nn.GELU())
        self.blocks=nn.Sequential(nn.Linear(128,96),TemporalBlock(96,1,False),TemporalBlock(96,2,False))
        self.global_head=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,192))
        self.local_head=nn.Sequential(nn.Linear(288,128),nn.GELU(),nn.Linear(128,64))
        if mode in ('lips','mouth_only'):
            self.mouth=nn.Sequential(nn.Linear(40,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,128))
        self.register_buffer('pairs',torch.combinations(torch.arange(5),r=2))
    def forward(self,x):
        if self.mode=='right':
            x=without_left(x)
        elif self.mode in ('erase','erase_style') and self.training:
            x=torch.where(torch.rand(len(x),1,1,device=x.device)<.42,without_left(x),x)
        body=torch.cat([x[:,:,:12],x[:,:,12:20],x[:,:,185:193],x[:,:,358:361]],-1)
        h=torch.cat([self.hand(x[:,:,12:185]),self.hand(x[:,:,185:358]),self.torso(body)],-1)
        if self.mode in ('lips','mouth_only'):
            motion=self.mouth(x[:,:,361:])
            h=motion if self.mode=='mouth_only' else h+.5*motion
        if self.training and self.mode in ('style','full','erase_style'):
            h=style_mix(h)
        z=self.blocks(h)
        pool=torch.cat([z.mean(1),z.std(1),z.reshape(len(z),2,10,-1).mean(2).flatten(1),
                        z.reshape(len(z),4,5,-1).mean(2).flatten(1)],1)
        g=F.normalize(self.global_head(pool),dim=1)
        if self.mode=='global':return g,None
        parts=z.reshape(len(z),5,4,-1).mean(2)
        a,b=parts[:,self.pairs[:,0]],parts[:,self.pairs[:,1]]
        return g,F.normalize(self.local_head(torch.cat([a,b,b-a],-1)),dim=2)

def match(a,b):
    n,t,d=a.shape
    R=(a.reshape(-1,d)@b.reshape(-1,d).T).view(n,t,len(b),t)
    # Bidirectional best match among ordered pairs. No absolute phase is required.
    return .5*(R.amax(3).mean(1)+R.amax(1).mean(2))

def episodes(fit,labels,seed,steps):
    rng=np.random.default_rng(seed)
    by=[[] for _ in range(labels.max()+1)]
    for i in rng.permutation(fit):by[labels[i]].append(i)
    assert all(by)
    lengths=np.array(list(map(len,by)))
    lookup=np.zeros((len(by),max(lengths)),int)
    for i,x in enumerate(by):lookup[i,:len(x)]=x
    p=np.where(lengths>1,4.,1.)
    c=np.stack([rng.choice(len(by),96,replace=False,p=p/p.sum()) for _ in range(steps)])
    k=lengths[c]
    u=rng.integers(k)
    v=(u+1+rng.integers(np.maximum(k-1,1)))%k
    return np.concatenate([lookup[c,u],lookup[c,v]],1)

def fit_one(s,x,f,mode,seed,steps=450,encoder_only=False):
    fit,val=s.splits[f]
    file=OUT/f'{f}_{mode}_{seed}.npz'
    if file.exists():
        ck=np.load(file)
        assert np.array_equal(ck['fit'],fit) and np.array_equal(ck['valid'],val)
        return
    torch.manual_seed(seed)
    model=TupleNet(mode).to(DEVICE)
    mean=x[fit].mean((0,1));sd=x[fit].std((0,1)).clamp_min(.035)
    z=((x-mean)/sd).clamp(-5,5)
    batches=torch.tensor(episodes(fit,s.labels,seed,steps),device=DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    yy=torch.arange(96,device=DEVICE)
    def loss(sim):return .5*(F.cross_entropy(sim,yy)+F.cross_entropy(sim.T,yy))
    log.add('fit',track='T2',model=mode,seed=seed,split=f,steps=steps,n=len(fit),device=DEVICE,code=digest(__file__))
    for i,idx in enumerate(batches):
        inp=augment(z[idx])
        if mode in ('drop','full'):inp=missing(inp)
        g,h=model(inp)
        a,b=g.chunk(2)
        objective=loss(a@b.T/.08)
        if h is not None:
            objective=objective+.65*loss(match(*h.chunk(2))/.07)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        sched.step()
        if i in (0,149,299,449):log.add('loss',track='T2',split=f,model=mode,seed=seed,step=i+1,loss=objective.item())
    if encoder_only:
        path=file.with_suffix('.pt')
        torch.save(dict(model=model.state_dict(),mean=mean,sd=sd,fit=fit,valid=val,mode=mode,seed=seed),path)
        log.add('encoder_only',track='T2',model=mode,seed=seed,split=f,checkpoint=digest(path))
        return
    model.eval()
    with torch.no_grad():
        g,h=model(z)
        scores=(g[val]@g[fit].T).cpu().numpy()
        local=scores if h is None else torch.cat([match(sub,h[fit]) for sub in h[val].split(16)]).cpu().numpy()
    def reduce(x):
        out=np.full((len(val),len(s.mapping)),-np.inf,dtype='f')
        np.maximum.at(out.T,s.labels[fit],x.T)
        assert np.isfinite(out).all()
        return relative(out)
    glob,loc=reduce(scores),reduce(local)
    comb=glob*.55+loc*.45
    np.savez(file,fit=fit,valid=val,scores=comb,global_score=glob,local=loc)
    torch.save(dict(model=model.state_dict(),mean=mean,sd=sd,fit=fit,valid=val,mode=mode,seed=seed),file.with_suffix('.pt'))
    log.add('trained',track='T2',model=mode,seed=seed,split=f,sha256=digest(file),checkpoint=digest(file.with_suffix('.pt')))
    if f!='test':
        core,actual=baseline(f,val)
        for tag,score in [('alone',comb),('core',core+comb),('previous',actual+comb)]:
            log.add('score',track='T2',model=mode+' '+tag,split=f,seed=seed,**metrics(s,val,score))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',default=MODES,choices=MODES+['lips','mouth_only'])
    p.add_argument('--splits',nargs='+',default=ALL+['test'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    args=p.parse_args()
    s=rec()
    data=np.load(OLD/'T2_inputs.npz')
    assert np.array_equal(data['ids'][:len(s.train)],s.train.sequence_id.to_numpy(dtype=str))
    x=torch.tensor(data['x'],device=DEVICE)
    for f in args.splits:
        for seed in args.seeds:
            for mode in args.modes:
                fit_one(s,x if mode in ('lips','mouth_only') else x[:,:,:361],f,mode,seed)
