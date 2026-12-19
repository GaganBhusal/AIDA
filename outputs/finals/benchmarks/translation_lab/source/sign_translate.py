"""Small-data sign translators, with matched transfer and concept supervision controls."""
from collections import Counter
import argparse
import json
import time
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aida_nsl.data.tokenizer import DevanagariBPETokenizer
from finals_encoder_sweep import Encoder, augment
from sign_lab import (OUT, PRIOR, DATA, ALL, log, stage, dataset, evaluate_t1, t1_splits,
                      load_aida_tables, digest)

# arch, target vocabulary, transfer, auxiliary word objective, history masking, isolated sign examples
RECIPES = {
    'gru_base': ('BiGRU','word',False,False,0.,False),
    'gru_transfer': ('BiGRU','word',True,False,0.,False),
    'gru_concepts': ('BiGRU','word',True,True,.18,False),
    'tcn_concepts': ('DilatedTCN','word',True,True,.18,False),
    'attention_concepts': ('ConvAttention','word',False,True,.18,False),
    'gru_bpe': ('BiGRU','bpe',True,True,.18,False),
    'gru_lexicon': ('BiGRU','word',True,True,.18,True),
}


class Vocab:
    def __init__(self,phrases,mode,path):
        self.bpe = None
        if mode=='bpe':
            self.bpe = DevanagariBPETokenizer.train(phrases,path,192)
            self.size = self.bpe.vocab_size
        else:
            self.words = ['<PAD>','<BOS>','<EOS>','<UNK>']+sorted(set(' '.join(phrases).split()))
            self.lookup = {w:i for i,w in enumerate(self.words)}
            self.size = len(self.words)
            path.with_suffix('.json').write_text(json.dumps(self.words,ensure_ascii=False))

    def encode(self,s):
        return self.bpe.encode(s,True,True) if self.bpe else [1]+[self.lookup[w] for w in s.split()]+[2]

    def decode(self,ids):
        if self.bpe:
            return self.bpe.decode(ids)
        ids = list(ids)
        return ' '.join(self.words[i] for i in ids[:ids.index(2) if 2 in ids else None] if i>=4)


class Translator(nn.Module):
    def __init__(self,arch,vocab,concepts,history):
        super().__init__()
        self.encoder = Encoder(arch,361)
        del self.encoder.output
        self.lips = nn.Sequential(nn.Linear(40,32),nn.GELU(),nn.Linear(32,96))
        self.context = nn.GRU(96,64,batch_first=True,bidirectional=True)
        self.history = history
        self.tokens = nn.Embedding(vocab,128,padding_idx=0)
        self.decoder = nn.GRU(128,128,batch_first=True)
        self.init = nn.Linear(256,128)
        self.key = nn.Linear(128,128)
        self.query = nn.Linear(128,128)
        self.concepts = nn.Linear(128,concepts)
        self.readout = nn.Sequential(nn.Linear(384,192),nn.LayerNorm(192),nn.GELU(),
                                     nn.Dropout(.20),nn.Linear(192,vocab))
        self.drop = nn.Dropout(.15)

    def encode(self,x):
        z = self.encoder.model(self.encoder.project(x[:,:,:361]))
        if self.encoder.gru:
            z = z[0]
        z = z+.15*self.lips(x[:,:,361:])
        z = self.context(self.drop(z))[0]
        summary = torch.cat([z.mean(1),z.amax(1)],dim=1)
        return z,self.init(self.drop(summary)).tanh().unsqueeze(0)

    def decode(self,z,h,ids):
        if self.training and self.history:
            ids = torch.where((torch.rand_like(ids,dtype=torch.float)<self.history)&(ids>3),3,ids)
        q,h = self.decoder(self.drop(self.tokens(ids)),h)
        weights = (self.query(q) @ self.key(z).transpose(1,2)/128**.5).softmax(-1)
        v = weights@z
        return self.readout(torch.cat([q,v,q*v],dim=-1)),h

    @torch.no_grad()
    def predict(self,x,vocab,limit):
        self.eval()
        z,h = self.encode(x)
        token = torch.ones(len(x),1,dtype=torch.long,device=x.device)
        outputs=[]
        for step in range(limit):
            scores,h = self.decode(z,h,token)
            if step==0:
                scores[:,:,:4] = -torch.inf
            scores[:,:,:2] = -torch.inf
            scores[:,:,3] = -torch.inf
            token = scores.argmax(-1)
            outputs.append(token)
        return [vocab.decode(ids) for ids in torch.cat(outputs,dim=1).tolist()]


def train_one(train,raw,recognition,raw2,fit,valid,split,name,steps,seed,device):
    arch,mode,transfer,aux,mask,mix = RECIPES[name]
    tag = f'{split}_{name}_{seed}'
    path = OUT/'translators'/tag
    path.parent.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    start = time.monotonic()
    phrases = [unicodedata.normalize('NFC',p) for p in train.iloc[fit].phrase]
    assert not set(fit).intersection(valid)
    x = raw[fit]
    val = raw[valid]
    prefix = 'retro' if split=='retro' else 'test'
    if transfer:
        checkpoint = PRIOR/f'{prefix}_{arch}_all.pt'
        saved = torch.load(checkpoint,map_location=device,weights_only=False)
        assert saved['arch']==arch and len(saved['bank'])==(1614 if split=='retro' else len(recognition))
        mean = torch.cat([saved['mean'],x[:,:,361:].mean((0,1))])
        sd = torch.cat([saved['sd'],x[:,:,361:].std((0,1)).clamp_min(.02)])
    else:
        mean,sd = x.mean((0,1)),x.std((0,1)).clamp_min(.035)
    n = len(phrases)
    if mix:
        idx = np.asarray(saved['bank'])
        terms = [unicodedata.normalize('NFC',s) for s in recognition.iloc[idx].sign]
        # Randomly interleave true isolated-sign labels as short translation targets.
        x = torch.cat([x,F.interpolate(raw2[idx].transpose(1,2),size=60,mode='linear',align_corners=True).transpose(1,2)])
        phrases.extend(terms)
    x = ((x-mean)/sd).clamp(-5,5)
    val = ((val-mean)/sd).clamp(-5,5)
    vocab = Vocab(phrases,mode,path)
    ids = [torch.tensor(vocab.encode(s)) for s in phrases]
    y = nn.utils.rnn.pad_sequence(ids,batch_first=True).to(device)
    counts = Counter(w for p in phrases[:n] for w in set(p.split()))
    words = sorted(w for w,c in counts.items() if c>=2)
    concepts = torch.tensor([[float(w in p.split()) for w in words] for p in phrases],device=device)
    posweight = ((n-concepts[:n].sum(0))/concepts[:n].sum(0).clamp_min(1)).clamp(1,25)
    model = Translator(arch,vocab.size,len(words),mask).to(device)
    if transfer:
        model.encoder.load_state_dict({k:v for k,v in saved['model'].items() if not k.startswith('output.')})
    transferred = list(model.encoder.parameters())
    rest = [p for k,p in model.named_parameters() if not k.startswith('encoder.')]
    optimizer = torch.optim.AdamW([{'params':transferred,'lr':.00055 if transfer else .002},
                                   {'params':rest,'lr':.002}],weight_decay=.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00004)
    log.add('fit',track='T1',model=name,split=split,seed=seed,n_sentences=n,extra=len(phrases)-n,
            vocab=vocab.size,concepts=len(words),steps=steps,batch=32,recipe=RECIPES[name],
            parameters=sum(p.numel() for p in model.parameters()),transfer=str(checkpoint) if transfer else None)
    ix = rng.integers(n,size=(steps,32))
    if mix:
        ix[:,-6:] = rng.integers(n,len(x),size=(steps,6))
    ix = torch.as_tensor(ix,device=device)
    for step,index in enumerate(ix):
        seq = augment(x[index])
        z,h = model.encode(seq)
        target = y[index]
        logits,_ = model.decode(z,h,target[:,:-1])
        loss = F.cross_entropy(logits.transpose(1,2),target[:,1:],ignore_index=0,label_smoothing=.06)
        if aux:
            # Log-mean-exp pooling lets a word be explained by a short part of the clip.
            concept = torch.logsumexp(model.concepts(z),1)-np.log(z.shape[1])
            loss = loss+.35*F.binary_cross_entropy_with_logits(concept,concepts[index],pos_weight=posweight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        sched.step()
        if (step+1)%150==0 or step+1==steps or step==0:
            log.add('loss',track='T1',model=name,split=split,seed=seed,step=step+1,loss=float(loss.detach()))
    preds = model.predict(val,vocab,48 if mode=='bpe' else 14)
    if any(not s.strip() for s in preds):
        raise ValueError('Blank translation')
    torch.save(dict(state=model.state_dict(),mean=mean,sd=sd,words=words,recipe=RECIPES[name],
                    fit=fit,valid=valid,seed=seed,steps=steps,vocab=vocab.size),path.with_suffix('.pt'))
    path.with_suffix('.pred.json').write_text(json.dumps(preds,ensure_ascii=False))
    log.add('trained',track='T1',model=name,split=split,seed=seed,path=str(path.with_suffix('.pt')),
            seconds=round(time.monotonic()-start,2),sha256=digest(path.with_suffix('.pt')))
    return preds


def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train,subset,x = dataset('T1')
    rec,_,x2 = dataset('T2')
    raw = torch.from_numpy(x).to(device)
    raw2 = torch.from_numpy(x2[:len(rec)]).to(device)
    splits = t1_splits(train)
    splits['test'] = np.arange(len(train)),np.arange(len(train),len(raw))
    for split in args.splits:
        fit,valid = splits[split]
        for name in args.models:
            for seed in args.seeds:
                tag = f'{split}_{name}_{seed}'
                predfile = OUT/'translators'/f'{tag}.pred.json'
                if predfile.exists() and args.resume:
                    assert torch.load(predfile.with_name(tag+'.pt'),map_location='cpu',weights_only=False)['steps']==args.steps
                    preds = json.loads(predfile.read_text())
                    log.add('reuse',model=name,split=split,seed=seed,path=str(predfile))
                else:
                    preds = train_one(train,raw,rec,raw2,fit,valid,split,name,args.steps,seed,device)
                if split!='test':
                    evaluate_t1(f'{name} s{seed}',split,preds,train.iloc[valid].phrase.tolist(),seed=seed)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits',nargs='+',default=ALL,choices=ALL+['test'])
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--models',nargs='+',default=list(RECIPES),choices=list(RECIPES))
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--resume',action='store_true')
    with stage('translation',__file__):
        run(parser.parse_args())
