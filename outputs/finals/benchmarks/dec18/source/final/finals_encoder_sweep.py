"""Compare fixed-budget contrastive encoders on all recordings vs one per class."""
import hashlib
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from finals_alignment import DATA, DEST, extract
from score_finals_alignment import relative


def features(train, log):
    path = log.folder/'train_streams.npz'
    ids = train.sequence_id.to_numpy(dtype=str)
    if path.exists():
        blob = np.load(path)
        assert np.array_equal(blob['ids'],ids)
        return blob['x']
    log.add('preprocess',n=len(ids),source='labeled recognition only',frames=20)
    items = []
    for i,p in enumerate(train.path):
        _,streams = extract(p,temporal=True)
        items.append(np.concatenate(streams,axis=-1).clip(-4,4))
        if i%400==0:
            log.add('progress',prepared=i)
    x = np.stack(items).astype('f')
    assert np.isfinite(x).all() and x.shape[:2]==(len(train),20)
    np.savez(path,x=x,ids=ids)
    log.add('features',shape=x.shape,hash=hashlib.sha256(x.tobytes()).hexdigest())
    return x


class TemporalBlock(nn.Module):
    def __init__(self,width,dilation,attention):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(width,width,3,padding=dilation,dilation=dilation,groups=width),
                                  nn.Conv1d(width,2*width,1),nn.GLU(dim=1),nn.Dropout(.12))
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width,4,batch_first=True) if attention else None
        if attention:
            self.norm_attn = nn.LayerNorm(width)

    def forward(self,x):
        if self.attn is not None:
            a = self.norm_attn(x)
            x = x+self.attn(a,a,a,need_weights=False)[0]
        return x+self.conv(self.norm(x).transpose(1,2)).transpose(1,2)


class Encoder(nn.Module):
    def __init__(self,arch,channels,width=96):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(channels,width),nn.LayerNorm(width),nn.GELU())
        self.gru = arch=='BiGRU'
        if self.gru:
            self.model = nn.GRU(width,width//2,bidirectional=True,batch_first=True)
        else:
            self.model = nn.Sequential(*(TemporalBlock(width,d,arch=='ConvAttention') for d in (1,2)))
        self.output = nn.Sequential(nn.LayerNorm(4*width),nn.Linear(4*width,160))

    def forward(self,x):
        z = self.model(self.project(x))
        if self.gru:
            z = z[0]
        bins = z.reshape(len(z),4,5,-1).mean(2).flatten(1)
        return F.normalize(self.output(bins),dim=1)


def augment(x):
    n,t,c = x.shape
    grid = torch.arange(t,device=x.device,dtype=x.dtype)[None,:]
    noise = torch.rand(n,2,device=x.device)-.5
    warped = (grid + 2*noise[:,:1]*torch.sin(grid * (np.pi/(t-1))) + 2*noise[:,1:]).clamp(0,t-1)
    low = warped.long()
    batch = torch.arange(n,device=x.device)[:,None]
    x = torch.lerp(x[batch,low],x[batch,(low+1).clamp_max(t-1)],(warped-low).unsqueeze(-1))
    keep = torch.rand(n,1,c,device=x.device)>.15
    return x*keep + .04*torch.randn_like(x)


def fit_model(x,labels,fit,valid,arch,arm,steps,log,split,seed=42):
    # Removing repeats only affects this encoder. The independent verifiers stay fixed.
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    k = int(labels.max())+1
    groups = [[] for _ in range(k)]
    for idx in rng.permutation(fit):
        groups[labels[idx]].append(idx)
    if arm=='one':
        groups = [g[:1] for g in groups]
    bank = np.array([i for g in groups for i in g])
    assert all(groups) and set(bank).isdisjoint(valid)
    suffix = '' if seed==42 else f'_s{seed}'
    name = arch+' '+arm+suffix
    device = x.device
    log.add('fit',model=name,split=split,steps=steps,n_bank=len(bank),classes=k,
            seed=seed,lr=.0015,weight_decay=.01,batch=96,temperature=.08,device=str(device),
            bank_hash=hashlib.sha256(bank.tobytes()).hexdigest())
    start = time.monotonic()
    ref = x[bank]
    mean,sd = ref.mean((0,1)),ref.std((0,1)).clamp_min(.035)
    norm = ((x-mean)/sd).clamp(-5,5)
    net = Encoder(arch,x.shape[-1]).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    # Draw distinct classes. Different examples form a positive pair when available.
    lengths = np.array(list(map(len,groups)))
    lookup = np.zeros((k,max(lengths)),dtype=np.int64)
    for i,g in enumerate(groups):
        lookup[i,:len(g)] = g
    p = np.where(lengths>1,4.,1.)
    episodes = np.stack([rng.choice(k,96,replace=False,p=p/p.sum()) for _ in range(steps)])
    size = lengths[episodes]
    first = rng.integers(size)
    second = (first+1+rng.integers(np.maximum(size-1,1)))%size
    paired = np.concatenate([lookup[episodes,first],lookup[episodes,second]],axis=1)
    indices = torch.as_tensor(paired,device=device)
    target = torch.arange(96,device=device)
    for step in range(steps):
        a,b = net(augment(norm[indices[step]])).chunk(2)
        sim = a@b.T/.08
        loss = .5*(F.cross_entropy(sim,target)+F.cross_entropy(sim.T,target))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        schedule.step()
        if step==0 or (step+1)%100==0 or step+1==steps:
            log.add('loss',model=name,split=split,step=step+1,loss=float(loss.detach()),lr=schedule.get_last_lr()[0])
    net.eval()
    with torch.inference_mode():
        refs = torch.cat([net(chunk) for chunk in norm[bank].split(256)])
        centers = refs.new_zeros((k,refs.shape[1]))
        centers.index_add_(0,torch.as_tensor(labels[bank],device=device),refs)
        centers = F.normalize(centers)
        scores = (net(norm[valid])@centers.T).cpu().numpy()
    path = log.folder/f'{split}_{arch}_{arm}{suffix}.pt'
    torch.save(dict(arch=arch,model=net.state_dict(),mean=mean,sd=sd,centers=centers,
                    steps=steps,bank=bank,valid=valid,seed=seed),path)
    log.add('trained',model=name,split=split,seconds=round(time.monotonic()-start,3),
            parameters=sum(p.numel() for p in net.parameters()),path=str(path))
    return relative(scores)


def run(suite,steps):
    assert steps>0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log = suite.log
    log.add('hardware',device=str(device),gpu=torch.cuda.get_device_name() if device.type=='cuda' else None)
    x = torch.from_numpy(features(suite.train,log)).to(device)
    for split in ['fold0','fold1','retro','fold2','fold3','fold4']:
        fit,valid = suite.splits[split]
        dual = np.load(DEST/f'{split}_dual.npz')
        verifier = dual['shape']+dual['motion']
        for arm in ['all','one']:
            results = []
            for arch in ['BiGRU','DilatedTCN','ConvAttention']:
                name = arch+' '+arm
                scores = fit_model(x,suite.labels,fit,valid,arch,arm,steps,log,split)
                results.append(scores)
                np.savez(log.folder/f'{split}_{arch}_{arm}.npz',scores=scores,valid=valid)
                suite.score(name,split,scores)
                suite.score(name+' + verifiers',split,scores+verifier)
                if 'three_way' in dual:
                    suite.score(name+' + dual',split,scores+dual['three_way'])
                log.summarize()
            avg = np.mean(results,axis=0)
            suite.score('New encoders '+arm,split,avg)
            suite.score('New encoders '+arm+' + verifiers',split,avg+verifier)
            if 'three_way' in dual:
                suite.score('New encoders '+arm+' + dual',split,avg+dual['three_way'])
            log.summarize()
