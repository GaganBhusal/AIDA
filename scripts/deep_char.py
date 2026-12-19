"""Two-fold follow-up. Can a character decoder recover new words from frozen visual slots?"""
from collections import Counter
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from deep_data import OUT, LOG, DATA, FOLDS, data, digest, norm, tables
from deep_text import DEV, SegmentTranslator, distort, make_target, synthetic
from aida_nsl.training.metrics import compute_track1_metrics


class Speller(nn.Module):
    def __init__(self, alphabet):
        super().__init__()
        self.start = nn.Sequential(nn.LayerNorm(192), nn.Dropout(.2), nn.Linear(192, 192), nn.Tanh())
        self.embed = nn.Embedding(alphabet, 48)
        self.gru = nn.GRU(48, 192, batch_first=True)
        self.head = nn.Linear(192, alphabet)

    def forward(self, x, prefix):
        return self.head(self.gru(self.embed(prefix), self.start(x)[None])[0])

    @torch.no_grad()
    def spell(self, x, chars, length):
        hidden = self.start(x)[None]
        token = torch.ones((len(x),1), dtype=torch.long, device=x.device)
        emissions = []
        for _ in range(length):
            h,hidden = self.gru(self.embed(token),hidden)
            logits = self.head(h)
            logits[:,:,:2] = -torch.inf
            token = logits.argmax(2)
            emissions.append(token)
        return [''.join(chars[i-3] for i in seq[:seq.index(2) if 2 in seq else len(seq)])
                for seq in torch.cat(emissions,dim=1).tolist()]


def run(f, x, isolated, a, b, splits):
    train, val = splits[f]
    tag = json.loads((OUT/'T1_selection.json').read_text())['model']
    source = OUT/f'T_{f}_{tag}_943.pt'
    ck = torch.load(source,map_location=DEV,weights_only=False)
    assert np.array_equal(train, ck['fit']) and np.array_equal(val,ck['val'])
    vocab = ck['words']
    letters = sorted(set(''.join(vocab)))
    codes = {c:i+3 for i,c in enumerate(letters)}
    length = max(map(len,vocab))+1
    sequences = torch.zeros((len(vocab), length+1), dtype=torch.long, device=DEV)
    for i,w in enumerate(vocab):
        sequences[i,:len(w)+2] = torch.tensor([1]+[codes[c] for c in w]+[2],device=DEV)
    ids = {w:i for i,w in enumerate(vocab)}
    phrases = [norm(w).split() for w in a.iloc[train].phrase]
    target,count = make_target(phrases,ids)
    bank = ck['bank']
    labs = torch.tensor([ids[norm(w)] for w in b.iloc[bank].sign],device=DEV)
    normalize = lambda z: ((z-ck['mu'])/ck['sd']).clamp(-5,5)
    real = normalize(x[train])
    gallery = normalize(isolated[bank])
    encoder = SegmentTranslator(len(vocab),tag=='adaptive').to(DEV)
    encoder.load_state_dict(ck['state'])
    encoder.eval().requires_grad_(False)
    features = []
    hook = encoder.project.register_forward_hook(lambda mod, args, output: features.append(output))
    def slots(seq,n):
        h,c = encoder.encode(seq)
        logits = encoder.decode(h,c,n)
        return features.pop(),logits
    torch.manual_seed(943)
    # Precompute training-only augmented word vectors and their spelling targets.
    xs,ys = [],[]
    for _ in range(12):
        warped,_ = distort(real)
        xs.append(slots(warped,count)[0][target>=0])
        ys.append(target[target>=0])
        syn,sy,_ = synthetic(gallery,labs,120,True)
        z = slots(distort(syn)[0],(sy>=0).sum(1))[0]
        xs.append(z[sy>=0])
        ys.append(sy[sy>=0])
    features_fit,labels = torch.cat(xs),torch.cat(ys)
    net = Speller(len(letters)+3).to(DEV)
    optim = torch.optim.AdamW(net.parameters(),lr=.003)
    steps = 750
    sched = torch.optim.lr_scheduler.OneCycleLR(optim,.003,total_steps=steps,pct_start=.1)
    LOG.add('char_start',track='T1',split=f,seed=943,steps=steps,n=len(train),source=digest(__file__),
            frozen=digest(source),characters=len(letters),vectors=len(features_fit))
    for step in range(1,steps+1):
        ix = torch.randint(len(labels),(192,),device=DEV)
        y = sequences[labels[ix]]
        logits = net(features_fit[ix],y[:,:-1])
        loss = F.cross_entropy(logits.transpose(1,2),y[:,1:],ignore_index=0)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        optim.step()
        sched.step()
        if step%150==0:
            LOG.add('char_loss',split=f,step=step,loss=loss.item())
    net.eval()
    original = np.load(source.with_suffix('.npz'))
    n = torch.tensor(original['estimate'].round().astype('int64'),device=DEV)
    z,logits = slots(normalize(x[val]),n)
    hook.remove()
    conf = logits.softmax(2).amax(2).tolist()
    words = np.array(net.spell(z.flatten(0,1),letters,length)).reshape(len(val),-1)
    old = original['pred'].tolist()
    text = {'words':old, 'characters':[], 'fallback':[]}
    for p,candidates,prob in zip(old, words, conf):
        seq = p.split()
        text['characters'].append(' '.join(w or t for w,t in zip(candidates,seq)))
        text['fallback'].append(' '.join(w if w and c<.35 else t for w,t,c in zip(candidates,seq,prob)))
    refs = a.iloc[val].phrase.tolist()
    stats = {}
    for k,pred in text.items():
        novel = [Counter(w for w in norm(p).split() if w not in ids) for p in pred]
        stats[k] = dict(**compute_track1_metrics(pred,refs,data_dir=DATA),
                        new=sum(sum(q.values()) for q in novel),
                        hits=sum(sum((q&Counter(norm(t).split())).values()) for q,t in zip(novel,refs)))
    path = OUT/'spelling'/f'{f}.pt'
    path.parent.mkdir(exist_ok=True)
    torch.save(dict(model=net.state_dict(),letters=letters,train=train,val=val,source=digest(source)),path)
    (path.with_suffix('.json')).write_text(json.dumps(dict(text=text,metrics=stats),ensure_ascii=False,indent=2))
    LOG.add('char_done',split=f,weight_hash=digest(path),pred_hash=digest(path.with_suffix('.json')),metrics=stats)
    print(f,stats,flush=True)
    return stats


if __name__=='__main__':
    a,b,_,sp,_ = tables()
    x,iso = [torch.tensor(data(t)['x'],device=DEV) for t in ('T1','T2')]
    rows = {f:run(f,x,iso,a,b,sp) for f in FOLDS[:2]}
    result = {k:np.mean([v[k]['t1_score'] for v in rows.values()]) for k in rows['fold0']}
    print('Mean',result)
    (OUT/'spelling.json').write_text(json.dumps(dict(scores=rows,mean=result),indent=2))
