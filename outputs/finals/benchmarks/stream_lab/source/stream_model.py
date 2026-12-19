"""Dedicated variable-length motion-to-text translator with auxiliary temporal alignment."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def valid_mask(n,t):
    return torch.arange(t,device=n.device)[None,:] < n[:,None]


def warp(x,n,rate):
    """Change pace and smoothly bend the sample grid, preserving both endpoints."""
    b,t,d = x.shape
    lengths = (n*rate).round().long().clamp(min=12,max=t)
    grid = (torch.arange(t,device=x.device)[None,:]/(lengths-1)[:,None]).clamp_max(1)
    bend = (torch.rand(b,1,device=x.device)-.5)*.16
    source = (grid + bend*torch.sin(grid*(2*np.pi)))*(n-1)[:,None]
    source = source.clamp_min(0).minimum((n-1)[:,None].float())
    lo = source.long()
    ix = torch.arange(b,device=x.device)[:,None]
    new = torch.lerp(x[ix,lo],x[ix,(lo+1).clamp_max(t-1)],(source-lo).unsqueeze(-1))
    return new*valid_mask(lengths,t).unsqueeze(-1),lengths


def augment(x,n,mode):
    b,t,d = x.shape
    if mode in ('speed','combined','splice'):
        rate = .82+.36*torch.rand(b,device=x.device)
        x,n = warp(x,n,rate)
    if mode in ('mask','combined','splice'):
        # Mask one span and one finger trajectory, not unrelated scalar channels.
        width = (n*torch.rand(b,device=x.device)*.13).round().long()
        start = ((n-width+1)*torch.rand(b,device=x.device)).long()
        a = torch.arange(t,device=x.device)[None,:]
        hide = (a>=start[:,None])&(a<(start+width)[:,None])
        finger = torch.randint(0,18,(b,1),device=x.device)
        channels = torch.arange(d,device=x.device)[None,:]
        drop = (channels<120)&(channels//12==finger)
        x = x.masked_fill(hide.unsqueeze(-1)|drop.unsqueeze(1),0)
    if mode=='occlusion':
        # Missing observations in a contiguous region for a short interval.
        left = torch.rand(b,1,device=x.device)<.5
        start = ((n*.75)*torch.rand(b,device=x.device)).long()
        radius = (n*.17).round().long()
        a = torch.arange(t,device=x.device)[None,:]
        hide = (a>=start[:,None])&(a<(start+radius)[:,None])
        c = torch.arange(d,device=x.device)[None,:]
        local = torch.where(left,c<60,(c>=60)&(c<120))
        x = x.masked_fill(hide[:,:,None]&local[:,None,:],0)
    return x,n


class MotionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.hand = nn.Sequential(nn.Linear(60,40),nn.LayerNorm(40),nn.GELU())
        self.context = nn.Sequential(nn.Linear(58,32),nn.LayerNorm(32),nn.GELU())
        self.temporal = nn.Sequential(nn.Conv1d(112,112,5,groups=112),nn.Conv1d(112,112,1),nn.GELU())
        self.rnn = nn.GRU(112,128,batch_first=True)
        self.norm = nn.LayerNorm(128)

    def forward(self,x,n):
        valid = valid_mask(n,x.shape[1])
        h = torch.cat([self.hand(x[:,:,:60]),self.hand(x[:,:,60:120]),self.context(x[:,:,120:])],-1)
        h = h+self.temporal(F.pad(h.transpose(1,2),(4,0))).transpose(1,2)
        z = self.norm(self.rnn(h)[0])
        return z*valid[:,:,None],valid


class SentenceModel(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.encoder = MotionEncoder()
        self.embed = nn.Embedding(size,128,padding_idx=0)
        self.init = nn.Linear(256,128)
        self.decoder = nn.GRU(128,128,batch_first=True)
        self.key = nn.Linear(128,128)
        self.query = nn.Linear(128,128)
        self.drop = nn.Dropout(.18)
        self.out = nn.Sequential(nn.Linear(384,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.18),nn.Linear(160,size))
        self.align = nn.Linear(128,size)

    def encode(self,x,n):
        z,mask = self.encoder(x,n)
        pooled = torch.cat([z.sum(1)/n[:,None],z.masked_fill(~mask[:,:,None],-1e4).amax(1)],1)
        h = self.init(self.drop(pooled)).tanh().unsqueeze(0)
        return z,mask,h

    def decode(self,z,mask,h,ids):
        if self.training:
            ids = torch.where((ids>=4)&(torch.rand(ids.shape,device=ids.device)<.12),3,ids)
        q,h = self.decoder(self.drop(self.embed(ids)),h)
        a = self.query(q)@self.key(z).transpose(1,2)/128**.5
        v = a.masked_fill(~mask[:,None,:],-1e4).softmax(-1)@z
        return self.out(torch.cat([q,v,q*v],-1)),h

    @torch.inference_mode()
    def generate(self,x,n,words):
        self.eval()
        z,m,h = self.encode(x,n)
        token = torch.ones(len(x),1,dtype=torch.long,device=x.device)
        parts = []
        for i in range(14):
            logits,h = self.decode(z,m,h,token)
            logits[:,:,:2] = -torch.inf
            logits[:,:,3] = -torch.inf
            if i==0:
                logits[:,:,2] = -torch.inf
            token = logits.argmax(-1)
            parts.append(token)
        def text(row):
            return ' '.join(words[i] for i in row[:row.index(2) if 2 in row else None] if i>=4)
        return [text(row) for row in torch.cat(parts,1).tolist()]


def choose_bank(labels,available,exact,mode,seed):
    """Random control matches the shared bank's class counts and shot histogram."""
    if mode=='all':
        return available.copy()
    if mode=='shared':
        return available[exact]
    if mode!='matched':
        raise ValueError(mode)
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    kept = labels[available[exact]]
    others = available[~exact]
    by_class = {}
    for i in others:
        by_class.setdefault(labels[i],[]).append(i)
    out = []
    for count in sorted(np.unique(kept,return_counts=True)[1],reverse=True):
        eligible = [k for k,v in by_class.items() if len(v)>=count]
        key = eligible[rng.integers(len(eligible))]
        out.extend(rng.choice(by_class.pop(key),size=count,replace=False).tolist())
    assert len(out)==len(kept) and not set(out).intersection(available[exact])
    return np.asarray(out,dtype=np.int64)
