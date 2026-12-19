"""Duration-sensitive non-autoregressive translation with supervised synthetic boundaries."""
from collections import Counter
import argparse,time,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from deep_data import OUT,PREV,DATA,LOG,FOLDS,tables,norm,data,digest
from transfer_slots import make_target
from transfer_paths import best_path
from finals_encoder_sweep import TemporalBlock
from aida_nsl.training.metrics import compute_track1_metrics
DEV='cuda' if torch.cuda.is_available() else 'cpu'
MODES=('fixed','variable','adaptive')
STEPS=1350
N=11

def synthetic(bank,ids,batch,variable):
    # Synthesize boundaries exactly and use no validation examples for either source.
    dev=bank.device
    k=torch.randint(2,8,(batch,),device=dev) if variable else torch.full((batch,),4,device=dev)
    pos=torch.arange(N,device=dev)[None,:]
    ix=torch.randint(len(ids),(batch,N),device=dev)
    duration=(.55+.9*torch.rand(batch,N,device=dev)) if variable else torch.ones(batch,N,device=dev)
    duration=duration*(pos<k[:,None]);duration=duration/duration.sum(1,keepdim=True)
    ends=duration.cumsum(1)
    t=(torch.arange(96,device=dev)+.5)/96
    token=(t[None,:,None]>ends[:,None,:]).sum(2).clamp_max(N-1)
    start=ends-duration
    time=((t[None,:]-start.gather(1,token))/duration.gather(1,token).clamp_min(.001)).clamp(0,1)
    clip=ix.gather(1,token)
    loc=time*(bank.size(1)-1);left=loc.long()
    frames=torch.lerp(bank[clip,left],bank[clip,(left+1).clamp_max(bank.size(1)-1)],(loc-left).unsqueeze(2))
    y=ids[ix].masked_fill(pos>=k[:,None],-100)
    return frames,y,(token+time)/k[:,None]

def distort(x,align=None):
    b,t,d=x.shape
    time=torch.linspace(0,1,t,device=x.device)[None,:]
    src=(time+.067*(2*torch.rand(b,1,device=x.device)-1)*torch.sin(time*6.283185)).clamp(0,1)*(t-1)
    i=src.long();row=torch.arange(b,device=x.device)[:,None]
    def warp(y):return torch.lerp(y[row,i],y[row,(i+1).clamp_max(t-1)],(src-i).unsqueeze(2))
    noise=torch.rand(b,1,d,device=x.device)>.115
    start=torch.randint(0,t,(b,1),device=x.device)
    gap=(torch.arange(t,device=x.device)-start).abs()<=2
    aug=warp(x).masked_fill(gap.unsqueeze(2),0.)*noise
    return aug,None if align is None else warp(align.unsqueeze(2)).squeeze(2)

class SegmentTranslator(nn.Module):
    def __init__(self,classes,adaptive):
        super().__init__()
        self.adaptive=adaptive
        self.hand=nn.Sequential(nn.Linear(144,64),nn.LayerNorm(64),nn.GELU())
        self.body=nn.Sequential(nn.Linear(58,48),nn.LayerNorm(48),nn.GELU())
        self.mix=nn.Sequential(nn.Linear(176,160),nn.LayerNorm(160),nn.Dropout(.12),
            TemporalBlock(160,1,False),TemporalBlock(160,3,False))
        self.context=nn.GRU(160,96,bidirectional=True,batch_first=True)
        self.keys=nn.Linear(192,96)
        self.query=nn.Linear(192,96)
        self.project=nn.Sequential(nn.Linear(384,192),nn.LayerNorm(192),nn.Dropout(.2))
        self.proxy=nn.Parameter(torch.randn(classes,192)*.05)
        self.rate=nn.Linear(192,1)
    def encode(self,x):
        context=torch.cat([x[:,:,135:144],x[:,:,279:]],2)
        z=self.mix(torch.cat([self.hand(x[:,:,:144]),self.hand(x[:,:,144:288]),self.body(context)],2))
        h=self.context(z)[0]
        speed=F.softplus(self.rate(h).squeeze(2))+.25 if self.adaptive else torch.ones_like(x[:,:,0])
        clock=(speed.cumsum(1)-.5*speed)/speed.sum(1,keepdim=True)
        return h,clock
    def decode(self,h,clock,k):
        d=clock[:,None,:]*k[:,None,None]-(torch.arange(N,device=h.device)[None,:,None]+.5)
        bias=-(d/.64).square()
        local=bias.softmax(2)@h
        attn=(self.query(local)@self.keys(h).transpose(1,2)/10+.40*bias.clamp_min(-22)).softmax(2)
        features=self.project(torch.cat([local,attn@h],2))
        return 24*(F.normalize(features,dim=2)@F.normalize(self.proxy).T)

def path_decode(index,values,vocab,counts,bank):
    from scipy.special import softmax
    edges=Counter()
    for words in bank:edges.update(zip(['']+words,words))
    probs=softmax(values,axis=2)
    return [best_path([dict(zip(vocab[indices],mass)) for indices,mass in zip(i[:k],p[:k])],edges,.55)
            for i,p,k in zip(index,probs,counts)]

def fit_one(f,mode,seed,arrays,steps=STEPS):
    a,b,splits,former,x,phase,signs,durations=arrays
    fit,val=splits[f]
    file=OUT/f'T_{f}_{mode}_{seed}.npz'
    if file.exists():
        prev=np.load(file)
        assert np.array_equal(prev['fit'],fit) and np.array_equal(prev['val'],val) and file.with_suffix('.pt').exists()
        return
    start=time.monotonic()
    torch.manual_seed(seed)
    bank=former if f=='retro' else np.arange(len(b))
    if f.startswith('strict'):
        held=set(a.iloc[val].participant_id)
        bank=bank[~b.iloc[bank].participant_id.isin(held).to_numpy()]
        assert held.isdisjoint(a.iloc[fit].participant_id) and held.isdisjoint(b.iloc[bank].participant_id)
    bank=bank[b.iloc[bank].sign.map(lambda w:len(norm(w).split())==1).to_numpy()]
    labels=b.iloc[bank].sign.map(norm).tolist()
    phrases=[norm(t).split() for t in a.iloc[fit].phrase]
    vocab=sorted(set(labels)|{w for p in phrases for w in p})
    lookup={w:j for j,w in enumerate(vocab)}
    ids=torch.tensor([lookup[w] for w in labels],device=DEV)
    targets,ln=make_target(phrases,lookup)
    query=val if f!='test' else np.arange(len(a),len(x))
    reg=Ridge(alpha=.5).fit(np.log1p(durations[fit,None]),ln.cpu().numpy())
    estimate=reg.predict(np.log1p(durations[query,None])).clip(2,N)
    count=np.rint(estimate).astype(int)
    mu=x[fit].mean((0,1));sd=x[fit].std((0,1)).clamp_min(.035)
    train=((x[fit]-mu)/sd).clamp(-5,5)
    motion=((phase[fit]-mu)/sd).clamp(-5,5)
    gallery=((signs[bank]-mu)/sd).clamp(-5,5)
    valid=((x[query]-mu)/sd).clamp(-5,5)
    net=SegmentTranslator(len(vocab),mode=='adaptive').to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.02)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0018,total_steps=steps,pct_start=.065,div_factor=6,final_div_factor=20.)
    order=torch.tensor(np.random.default_rng(seed).integers(len(fit),size=(steps,32)),device=DEV)
    print('Training',f,mode,seed,steps,flush=True)
    LOG.add('fit',track='T1',model=mode,split=f,seed=seed,steps=steps,device=DEV,n=len(fit),dictionary=len(bank),
            params=sum(v.numel() for v in net.parameters()),source=digest(__file__))
    for step,ix in enumerate(order,1):
        seq=train[ix]
        if mode=='adaptive':
            seq=torch.lerp(seq,motion[ix],torch.rand(len(ix),1,1,device=DEV)*.65)
        syn,sy,align=synthetic(gallery,ids,16,mode!='fixed')
        xx,_=distort(seq);ss,aligned=distort(syn,align)
        h,clock=net.encode(torch.cat([xx,ss]))
        target=torch.cat([targets[ix],sy])
        k=(target!=-100).sum(1)
        logits=net.decode(h,clock,k)
        ce=F.cross_entropy(logits.transpose(1,2),target,label_smoothing=.055,reduction='none')
        loss=ce[:32].sum()/k[:32].sum()+.45*ce[32:].sum()/k[32:].sum()
        if mode=='adaptive':
            loss=loss+3.*(clock[32:]-aligned).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step();sch.step()
        if step%150==0 or step==1:
            LOG.add('loss',track='T1',split=f,seed=seed,model=mode,step=step,loss=float(loss.detach()),seconds=time.monotonic()-start)
        if step==steps or (f in FOLDS[:2] and step in (150,420,750,1050)):
            net.eval()
            with torch.no_grad():
                h,clock=net.encode(valid)
                out=net.decode(h,clock,torch.tensor(count,device=DEV))
                top=out.topk(12,dim=-1)
                pred=path_decode(top.indices.cpu().numpy(),top.values.cpu().numpy(),np.asarray(vocab),count,phrases)
                if f!='test':
                    score=compute_track1_metrics(pred,a.iloc[val].phrase.tolist(),data_dir=DATA)
                    LOG.add('curve',track='T1',model=mode,seed=seed,split=f,step=step,**score)
                    print(f,mode,step,round(score['t1_score'],5),flush=True)
                if step==steps:
                    ranks=[]
                    for length in range(2,N+1):
                        val_logits=net.decode(h,clock,torch.full((len(query),),length,device=DEV))
                        ranks.append(val_logits.topk(12,dim=-1))
            net.train()
    torch.save(dict(state=net.state_dict(),mu=mu,sd=sd,bank=bank,fit=fit,val=val,seed=seed,words=vocab,mode=mode,
              steps=steps,reg=[reg.coef_.tolist(),float(reg.intercept_)]),file.with_suffix('.pt'))
    np.savez(file,fit=fit,val=val,bank=bank,pred=pred,estimate=estimate,words=vocab,
             token=torch.stack([r.indices for r in ranks],1).cpu().numpy().astype('int32'),
             logits=torch.stack([r.values for r in ranks],1).cpu().numpy())
    LOG.add('finished',track='T1',model=mode,seed=seed,split=f,seconds=time.monotonic()-start,sha256=digest(file),
            checkpoint=digest(file.with_suffix('.pt')),path=file.name)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    p.add_argument('--splits',nargs='+',default=FOLDS[:2])
    p.add_argument('--seeds',type=int,nargs='+',default=[943])
    args=p.parse_args()
    a,b,_,splits,former=tables()
    raw=data('T1');other=data('T2')
    arrays=(a,b,splits,former,torch.tensor(raw['x'],device=DEV),torch.tensor(raw['motion'],device=DEV),
            torch.tensor(other['x'][:len(b)],device=DEV),raw['info'][:,0])
    for f in args.splits:
        for seed in args.seeds:
            for mode in args.modes:fit_one(f,mode,seed,arrays)
