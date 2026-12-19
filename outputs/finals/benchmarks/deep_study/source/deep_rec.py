"""Long-schedule, visibility-aware metric learning with a training-only negative memory."""
import argparse,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from deep_data import OUT,LOG,data,suite,FOLDS,digest,PREV
from transfer_data import metrics,baseline
from transfer_match import episodes,match
from transfer_unseen import class_folds
from finals_encoder_sweep import TemporalBlock
from score_finals_alignment import relative
DEV='cuda' if torch.cuda.is_available() else 'cpu'
STEPS=1500
MODES=('dense','memory','restore')
class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.hand=nn.Sequential(nn.Linear(144,64),nn.LayerNorm(64),nn.GELU())
        self.body=nn.Sequential(nn.Linear(18,32),nn.LayerNorm(32),nn.GELU())
        self.input=nn.Sequential(nn.Linear(160,128),nn.LayerNorm(128))
        self.blocks=nn.Sequential(TemporalBlock(128,1,False),TemporalBlock(128,2,False),TemporalBlock(128,4,False))
        self.project=nn.Sequential(nn.LayerNorm(128*8),nn.Linear(128*8,256))
        self.segment=nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Linear(128,64))
        self.rebuild=nn.Linear(128,144)
        self.register_buffer('pairs',torch.combinations(torch.arange(6),r=2))
    def forward(self,x):
        z=self.input(torch.cat([self.hand(x[:,:,:144]),self.hand(x[:,:,144:288]),
                                self.body(torch.cat((x[:,:,135:144],x[:,:,279:288]),2))],2))
        z=self.blocks(z)
        multi=torch.cat([z.mean(1),z.std(1),z.reshape(len(x),2,24,128).mean(2).flatten(1),
                         z.reshape(len(x),4,12,128).mean(2).flatten(1)],1)
        blocks=z.reshape(len(x),6,8,128).mean(2)
        a,b=blocks[:,self.pairs[:,0]],blocks[:,self.pairs[:,1]]
        h=self.segment(torch.cat([a,b,b-a],2))
        return F.normalize(self.project(multi),dim=-1),F.normalize(h,dim=-1),z

def augment(x,y):
    # Interpolate between ordinary time and a clock that devotes more samples to fast movement.
    b,t,d=x.shape
    x=torch.lerp(x,y,torch.rand(b,1,1,device=x.device))
    grid=torch.linspace(0,1,t,device=x.device)[None,:]
    r=torch.rand(b,3,device=x.device)-.5
    u=grid+.16*r[:,:1]*torch.sin(grid*6.283185)+.12*r[:,1:2]+.22*r[:,2:]*(grid-.5)
    idx=u.clamp(0,1)*(t-1)
    i=idx.long();row=torch.arange(b,device=x.device)[:,None]
    clean=torch.lerp(x[row,i],x[row,(i+1).clamp_max(t-1)],(idx-i).unsqueeze(-1))
    starts=torch.randint(0,t-6,(b,1),device=x.device)
    hide=(torch.arange(t,device=x.device)[None,:]-starts).abs()<4
    z=clean.masked_fill(hide[:,:,None],0.)
    z=z*(torch.rand(b,1,d,device=x.device)>.12)+.025*torch.randn_like(z)
    return z,clean,hide

def negative_loss(g,y,bank,seen,indices):
    # Repeated labels are never treated as negatives, including past views of the query.
    a,b=g.chunk(2)
    positive=torch.cat([(a*b).sum(1)]*2)[:,None]
    other=(g@bank.T).masked_fill((y[indices,None]==y[None,:])|~seen[None,:],-100.)
    return F.cross_entropy(torch.cat([positive,other],1)/.075,torch.zeros(len(g),dtype=torch.long,device=g.device))

@torch.no_grad()
def infer(model,x,y,bank,val,labels):
    model.eval()
    ids=np.r_[bank,val]
    reps=[]
    for raw in (x,y):
        parts=[model(batch)[:2] for batch in raw[ids].split(192)]
        g,h=[torch.cat(group) for group in zip(*parts)]
        n=len(bank)
        global_score=g[n:]@g[:n].T
        local=torch.cat([match(q,h[:n]) for q in h[n:].split(12)])
        def reduce(scores):
            out=np.full((labels.max()+1,len(val)),-np.inf,dtype='f')
            np.maximum.at(out,labels[bank],scores.cpu().numpy().T)
            assert np.isfinite(out).all()
            return relative(out.T)
        reps.append(.55*reduce(global_score)+.45*reduce(local))
    model.train()
    return np.mean(reps,0),reps[0]

def splits(s):
    regular={f:(t,t,v) for f,(t,v) in s.splits.items()}
    for f,t,b,v in class_folds(s.labels):regular[f]=(t,b,v)
    return regular

def old(s,f,val,complete=False):
    if f.startswith('novel'):
        return np.mean([np.load(PREV/f'{f}_eval_{mode}.npz')['scores'] for mode in ['global','tuples','drop','full']],0)
    core,full=baseline(f,val)
    t=[]
    for seed in [42,137,2026]:
        path=PREV/f'{f}_tuples_{seed}.npz'
        ck=np.load(path)
        assert np.array_equal(ck['valid'],val)
        t.append(ck['scores'])
    base=full/5 if complete and f in ('fold0','fold1','retro','test') else core/4
    return .5*(base+np.mean(t,0))

def fit(s,f,mode,seed,raw,phase,steps=STEPS,partition=None):
    file=OUT/f'R_{f}_{mode}_{seed}.npz'
    train,bank,val=splits(s)[f] if partition is None else partition
    if file.exists():
        prev=np.load(file)
        assert np.array_equal(prev['train'],train) and np.array_equal(prev['val'],val) and file.with_suffix('.pt').exists()
        return
    start=time.monotonic()
    torch.manual_seed(seed)
    _,labs=np.unique(s.labels[train],return_inverse=True)
    idx=torch.tensor(episodes(np.arange(len(train)),labs,seed,steps),device=DEV)
    y=torch.tensor(labs,device=DEV)
    mu=raw[train].mean((0,1));sd=raw[train].std((0,1)).clamp_min(.035)
    x=((raw-mu)/sd).clamp(-5,5);p=((phase-mu)/sd).clamp(-5,5)
    tx=x[train];tp=p[train]
    net=Dense().to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=.00125,weight_decay=.025)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.00125,total_steps=steps,pct_start=.08,div_factor=8.,final_div_factor=30.)
    known=torch.zeros(len(train),dtype=torch.bool,device=DEV)
    memory=tx.new_zeros((len(train),256))
    truth=torch.arange(96,device=DEV)
    def contrast(logits):return .5*(F.cross_entropy(logits,truth)+F.cross_entropy(logits.T,truth))
    LOG.add('fit',track='T2',model=mode,split=f,seed=seed,n=len(train),steps=steps,device=DEV,
            params=sum(v.numel() for v in net.parameters()),source=digest(__file__))
    print('Training',f,mode,seed,steps,flush=True)
    for step,ix in enumerate(idx,1):
        xn,clean,mask=augment(tx[ix],tp[ix])
        g,h,z=net(xn)
        a,b=g.chunk(2)
        loss=contrast(a@b.T/.08)+.60*contrast(match(*h.chunk(2))/.07)
        if mode!='dense':
            loss=loss+.5*negative_loss(g,y,memory,known,ix)
        if mode=='restore':
            err=F.smooth_l1_loss(net.rebuild(z),clean[:,:,:144],reduction='none')
            loss=loss+1.5*(err.mean(-1)*mask).sum()/mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sch.step()
        if mode!='dense':
            with torch.no_grad():
                # Distinct classes per half, so updates never race on duplicate indices.
                for ii,gg in zip(ix.chunk(2),g.chunk(2)):
                    memory[ii]=F.normalize(.35*memory[ii]+.65*gg,dim=1)
                    known[ii]=True
        if step%150==0 or step==1:
            LOG.add('loss',track='T2',model=mode,split=f,seed=seed,step=step,loss=float(loss.detach()),seconds=time.monotonic()-start)
        if step==steps or (f in ('fold0','fold1') and step in [150,450,900,1200]):
            score,linear=infer(net,x,p,bank,val,s.labels)
            if f!='test':
                row=metrics(s,val,score)
                LOG.add('curve',track='T2',split=f,model=mode,seed=seed,step=step,**row)
                print(f,mode,step,round(row['score'],5),'top5',round(row['top5'],4),flush=True)
    torch.save(dict(model=net.state_dict(),mu=mu,sd=sd,mode=mode,steps=steps,train=train,bank=bank,val=val,seed=seed),file.with_suffix('.pt'))
    np.savez(file,train=train,bank=bank,val=val,scores=score,linear=linear)
    LOG.add('finished',track='T2',model=mode,split=f,seed=seed,seconds=time.monotonic()-start,
            sha256=digest(file),checkpoint=digest(file.with_suffix('.pt')),path=file.name)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--splits',nargs='+',default=FOLDS[:2])
    parser.add_argument('--seeds',nargs='+',type=int,default=[943])
    args=parser.parse_args()
    s=suite();d=data('T2')
    x,p=[torch.tensor(d[k][:,:,:288],device=DEV) for k in ['x','motion']]
    for f in args.splits:
        for seed in args.seeds:
            for mode in args.modes:fit(s,f,mode,seed,x,p)
