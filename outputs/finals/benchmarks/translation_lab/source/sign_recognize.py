"""Evaluate multi-scale anatomical and temporal encoders with contrastive and class supervision."""
import argparse
import time
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from finals_encoder_sweep import TemporalBlock, augment
from sign_lab import OUT,PRIOR,DEST,log,stage,dataset,Benchmark,ALL,digest
from score_finals_alignment import relative

MODELS = ('pyramid','regional','regional_class')


class MetricNet(nn.Module):
    def __init__(self,variant,classes):
        super().__init__()
        self.regional = variant!='pyramid'
        if self.regional:
            self.hand = nn.Sequential(nn.Linear(173,48),nn.LayerNorm(48),nn.GELU())
            self.body = nn.Sequential(nn.Linear(31,32),nn.LayerNorm(32),nn.GELU())
            self.project = nn.Linear(128,96)
        else:
            self.project = nn.Sequential(nn.Linear(361,96),nn.LayerNorm(96),nn.GELU())
        self.blocks = nn.Sequential(TemporalBlock(96,1,False),TemporalBlock(96,2,False))
        self.repr = nn.Sequential(nn.LayerNorm(96*8),nn.Linear(96*8,192))
        if variant=='regional_class':
            self.proxy = nn.Parameter(torch.empty(classes,192))
            nn.init.normal_(self.proxy,std=.07)

    def forward(self,x):
        if self.regional:
            body = torch.cat([x[:,:,:12],x[:,:,12:20],x[:,:,185:193],x[:,:,358:361]],-1)
            y = torch.cat([self.hand(x[:,:,12:185]),self.hand(x[:,:,185:358]),self.body(body)],dim=-1)
        else:
            y = x
        z = self.blocks(self.project(y))
        parts = [z.mean(1),z.std(1),z.reshape(len(z),2,10,-1).mean(2).flatten(1),
                 z.reshape(len(z),4,5,-1).mean(2).flatten(1)]
        return F.normalize(self.repr(torch.cat(parts,1)),dim=1)


def fit_net(x,labels,fit,valid,name,f,seed,steps):
    device = x.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes = len(np.unique(labels))
    groups = [[] for _ in range(classes)]
    for i in rng.permutation(fit):
        groups[labels[i]].append(i)
    assert all(groups) and not set(fit).intersection(valid)
    lengths = np.array(list(map(len,groups)))
    table = np.zeros((classes,max(lengths)),dtype=np.int64)
    for i,g in enumerate(groups):
        table[i,:len(g)] = g
    p = np.where(lengths>1,4.,1.)
    episodes = np.stack([rng.choice(classes,96,replace=False,p=p/p.sum()) for _ in range(steps)])
    size = lengths[episodes]
    first = rng.integers(size)
    second = (first+1+rng.integers(np.maximum(size-1,1)))%size
    pair = np.concatenate([table[episodes,first],table[episodes,second]],axis=1)
    indices = torch.as_tensor(pair,device=device)
    target = torch.arange(96,device=device)
    y = torch.tensor(labels.copy(),device=device)
    mean,sd = x[fit].mean((0,1)),x[fit].std((0,1)).clamp_min(.035)
    z = ((x-mean)/sd).clamp(-5,5)
    model = MetricNet(name,classes).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    start = time.monotonic()
    log.add('fit',track='T2',model=name,split=f,seed=seed,steps=steps,n_train=len(fit),batch=96,
            optimizer='AdamW',lr=.0015,temperature=.08,class_weight=.35 if hasattr(model,'proxy') else 0,
            parameters=sum(p.numel() for p in model.parameters()),bank_hash=hashlib.sha256(fit.tobytes()).hexdigest())
    for step,ix in enumerate(indices):
        output = model(augment(z[ix]))
        a,b = output.chunk(2)
        sim = a@b.T/.08
        loss = .5*(F.cross_entropy(sim,target)+F.cross_entropy(sim.T,target))
        if hasattr(model,'proxy'):
            loss = loss+.35*F.cross_entropy(24*output@F.normalize(model.proxy).T,y[ix],label_smoothing=.03)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        sched.step()
        if step==0 or (step+1)%150==0:
            log.add('loss',track='T2',model=name,split=f,seed=seed,step=step+1,loss=float(loss.detach()))
    model.eval()
    with torch.no_grad():
        reps = torch.cat([model(a) for a in z[fit].split(256)])
        centers = reps.new_zeros((classes,reps.shape[1]))
        centers.index_add_(0,y[fit],reps)
        centers = F.normalize(centers)
        scores = relative((model(z[valid])@centers.T).cpu().numpy())
    folder = OUT/'recognizers'
    folder.mkdir(exist_ok=True)
    path = folder/f'{f}_{name}_{seed}.pt'
    torch.save(dict(model=model.state_dict(),mean=mean,sd=sd,centers=centers,seed=seed,
                    arch=name,steps=steps,fit=fit,valid=valid),path)
    np.savez(path.with_suffix('.npz'),scores=scores,valid=valid)
    log.add('trained',model=name,track='T2',split=f,seed=seed,path=str(path),
            sha256=digest(path),seconds=round(time.monotonic()-start,2))
    return scores


def run(args):
    suite = Benchmark(log)
    train,_,raw = dataset('T2')
    x = torch.from_numpy(raw[:,:,:361]).to('cuda' if torch.cuda.is_available() else 'cpu')
    suite.splits['test'] = np.arange(len(train)),np.arange(len(train),len(raw))
    for f in args.splits:
        fit,valid = suite.splits[f]
        dual = np.load(DEST/f'{f}_dual.npz')
        orig = np.load(PRIOR/f'{f}_DilatedTCN_all_s2026.npz')
        assert np.array_equal(orig['valid'],valid)
        tcn = orig['scores']
        verifier = dual['shape']+dual['motion']
        if f!='test':
            suite.score('TCN 2026',f,tcn)
            suite.score('TCN 2026 + verifiers',f,tcn+verifier)
            if 'three_way' in dual:
                suite.score('TCN 2026 + dual',f,tcn+dual['three_way'])
        for name in args.models:
            for seed in args.seeds:
                file = OUT/'recognizers'/f'{f}_{name}_{seed}.npz'
                if args.resume and file.exists():
                    cached = np.load(file)
                    assert np.array_equal(cached['valid'],valid)
                    scores = cached['scores']
                    log.add('reuse',model=name,split=f,seed=seed,path=str(file))
                else:
                    scores = fit_net(x,suite.labels,fit,valid,name,f,seed,450)
                if f=='test':
                    continue
                tag = f'{name} s{seed}'
                suite.score(tag,f,scores)
                suite.score(tag+' + verifiers',f,scores+verifier)
                suite.score(tag+' + TCN + verifiers',f,scores+tcn+verifier)
                if 'three_way' in dual:
                    suite.score(tag+' + dual',f,scores+dual['three_way'])
                    suite.score(tag+' + TCN + dual',f,scores+tcn+dual['three_way'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--splits',nargs='+',choices=ALL+['test'],default=ALL+['test'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[2026])
    parser.add_argument('--resume',action='store_true')
    with stage('recognition',__file__):
        run(parser.parse_args())
