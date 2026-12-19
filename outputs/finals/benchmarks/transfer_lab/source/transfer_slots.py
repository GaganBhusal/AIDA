"""Predict text in parallel from soft temporal slots and a training-only sign vocabulary."""
import argparse,json
import numpy as np
from sklearn.linear_model import Ridge
import torch
from torch import nn
from torch.nn import functional as F
from transfer_data import OUT,DATA,OLD,STREAM,log,tables,norm,digest
from aida_nsl.training.metrics import compute_track1_metrics
from finals_encoder_sweep import TemporalBlock

DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
N=11

def pool_weights(length,steps):
    pos=(torch.arange(steps,device=length.device)+.5)/steps
    slot=torch.arange(N,device=length.device)+.5
    d=pos[None,None,:]*length[:,None,None]-slot[None,:,None]
    return (-(d/.58).square()).softmax(-1)

def views(x):
    b,t,c=x.shape
    time=torch.linspace(0,1,t,device=x.device)[None,:]
    src=((time+.085*(torch.rand(b,1,device=x.device)-.5)*torch.sin(6.283185*time))*(t-1)).clamp(0,t-1)
    i=src.long();rows=torch.arange(b,device=x.device)[:,None]
    y=torch.lerp(x[rows,i],x[rows,(i+1).clamp_max(t-1)],(src-i).unsqueeze(2))
    mask=(torch.rand(b,1,c,device=x.device)<.12)
    start=torch.randint(0,t-3,(b,1),device=x.device)
    span=(torch.arange(t,device=x.device)-start).abs()<2
    return y.masked_fill(mask|span.unsqueeze(2),0.)

class Slots(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(401,144),nn.LayerNorm(144),nn.GELU(),nn.Dropout(.12))
        self.conv=nn.Sequential(TemporalBlock(144,1,False),TemporalBlock(144,3,False))
        self.context=nn.GRU(144,80,batch_first=True,bidirectional=True)
        self.key=nn.Linear(160,96)
        self.q=nn.Linear(160,96)
        self.project=nn.Sequential(nn.Linear(320,160),nn.LayerNorm(160),nn.Dropout(.15))
        self.proxy=nn.Parameter(torch.randn(k,160)*.05)
    def encode(self,x):
        return self.context(self.conv(self.embed(x)))[0]
    def classify(self,z,l):
        prior=pool_weights(l,z.size(1))
        anchor=prior@z
        a=self.q(anchor)@self.key(z).transpose(1,2)/10.
        att=(a+.45*prior.clamp_min(1.e-7).log()).softmax(-1)
        h=self.project(torch.cat([anchor,att@z],-1))
        return 24*(F.normalize(h,dim=-1)@F.normalize(self.proxy).T)

def make_target(rows,lookup):
    y=torch.full((len(rows),N),-100,dtype=torch.long,device=DEVICE)
    for j,p in enumerate(rows):
        y[j,:len(p)]=torch.tensor([lookup[w] for w in p],device=DEVICE)
    return y,(y!=-100).sum(1)

def synth(bank,ids,b):
    # Four independent isolated signs, preserving each whole clip and the sampled text order.
    i=torch.randint(len(bank),(b,4),device=bank.device)
    x=F.interpolate(bank[i].reshape(b*4,20,-1).transpose(1,2),size=15,mode='linear',align_corners=True)
    x=x.transpose(1,2).reshape(b,60,-1)
    y=torch.full((b,N),-100,device=x.device,dtype=torch.long)
    y[:,:4]=ids[i]
    return x,y

def run_one(f,mode,seed,x,isolated,a,b,fit,val,former,durations,steps=420):
    file=OUT/f'{f}_slots_{mode}_{seed}.npz'
    if file.exists():return
    torch.manual_seed(seed)
    phrases=[norm(p).split() for p in a.iloc[fit].phrase]
    bank=former if f=='retro' else np.arange(len(b))
    signs=b.iloc[bank].sign.map(norm).tolist()
    keep=np.array([len(w.split())==1 for w in signs])
    words=set(w for p in phrases for w in p)
    if mode!='text':words.update(w for w,k in zip(signs,keep) if k)
    vocab=sorted(words);lookup={w:i for i,w in enumerate(vocab)}
    y,l=make_target(phrases,lookup)
    lengths=l.cpu().numpy()
    # A scalar duration predictor is refit separately on each training set.
    reg=Ridge(alpha=.5).fit(np.log1p(durations[fit,None]),lengths)
    query=np.arange(len(a),len(x)) if f=='test' else val
    estimate=reg.predict(np.log1p(durations[query,None])).clip(2,N)
    mu=x[fit].mean((0,1));sd=x[fit].std((0,1)).clamp_min(.035)
    z=((x-mu)/sd).clamp(-4,4)
    if mode!='text':
        subset=((isolated[bank[keep]]-mu)/sd).clamp(-4,4)
        ids=torch.tensor([lookup[w] for w,k in zip(signs,keep) if k],device=DEVICE)
    net=Slots(len(vocab)).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    samples=torch.tensor(np.random.default_rng(seed).integers(len(fit),size=(steps,32)),device=DEVICE)
    train=z[fit]
    log.add('fit',track='T1',model=mode,seed=seed,split=f,words=len(vocab),n=len(fit),steps=steps,code=digest(__file__))
    def loss(x,y):
        r=net.classify(net.encode(views(x)),(y!=-100).sum(1))
        return F.cross_entropy(r.transpose(1,2),y,label_smoothing=.04)
    for step,ix in enumerate(samples):
        objective=loss(train[ix],y[ix])
        if mode=='synth':
            xx,yy=synth(subset,ids,16)
            objective=objective+.4*loss(xx,yy)
        elif mode=='dictionary':
            i=torch.randint(len(ids),(64,),device=DEVICE)
            h=net.encode(views(subset[i]))
            logits=net.classify(h,torch.ones(64,device=DEVICE))[:,0]
            objective=objective+.4*F.cross_entropy(logits,ids[i],label_smoothing=.04)
        opt.zero_grad(set_to_none=True);objective.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sched.step()
        if step in (0,139,279,419):log.add('loss',track='T1',split=f,model=mode,seed=seed,step=step+1,loss=objective.item())
    net.eval()
    with torch.no_grad():
        states=net.encode(z[query])
        score=torch.empty((len(query),len(fit)),device=DEVICE)
        for k in sorted(set(lengths)):
            ix=np.flatnonzero(lengths==k)
            logits=net.classify(states,torch.full((len(query),),int(k),device=DEVICE))[:,:k].log_softmax(-1)
            vals=logits[:,torch.arange(k,device=DEVICE)[None,:],y[ix,:k]]
            score[:,ix]=vals.mean(-1)
        guess=torch.tensor(estimate.round(),device=DEVICE).long()
        out=net.classify(states,guess)
        ids=out.argmax(2).cpu().numpy()
        pred=[' '.join(vocab[j] for j in row[:k]) for row,k in zip(ids,guess.tolist())]
        top=out.topk(6,dim=-1)
    torch.save(dict(state=net.state_dict(),mean=mu,sd=sd,fit=fit,val=val,vocab=vocab,seed=seed,
                    duration=[reg.coef_.tolist(),float(reg.intercept_)],mode=mode),file.with_suffix('.pt'))
    np.savez(file,fit=fit,val=val,pred=pred,estimate=estimate,scores=score.cpu().numpy(),words=vocab,
             token=top.indices.cpu().numpy(),logits=top.values.cpu().numpy())
    log.add('trained',track='T1',model=mode,seed=seed,split=f,sha256=digest(file),checkpoint=digest(file.with_suffix('.pt')))
    if f!='test':
        m=compute_track1_metrics(pred,a.iloc[val].phrase.tolist(),data_dir=DATA)
        log.add('score',track='T1',model=mode+' generated',split=f,seed=seed,score=m['t1_score'],metrics=m)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',default=['text','dictionary','synth'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--splits',nargs='+')
    args=p.parse_args()
    a,b,frame,splits,former=tables()
    raw=np.load(OLD/'T1_inputs.npz');other=np.load(OLD/'T2_inputs.npz')
    quality=np.load(OUT/'translation_quality.npz')
    assert np.array_equal(quality['ids'],raw['ids']) and np.array_equal(other['ids'][:len(b)],b.sequence_id.to_numpy(dtype=str))
    x=torch.tensor(raw['x'],device=DEVICE)
    isolated=torch.tensor(other['x'][:len(b)],device=DEVICE)
    for f in args.splits or list(splits):
        for mode in args.modes:run_one(f,mode,args.seed,x,isolated,a,b,*splits[f],former,quality['x'][:,1])
