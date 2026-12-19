"""Matched-budget retraining with independent camera perturbations and held-out probes."""
import argparse
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from pose_raw import OUT, BASE, LOG, FOLDS, GROUPS, tables, digest, suite, read
from deep_text import SegmentTranslator, make_target, norm, synthetic, distort, DEV, N
from deep_rec import Dense, augment, match, episodes, negative_loss, splits
from deep_strict import participant_splits

ARMS = ('level','jitter','smooth','anchor')
SEEDS = (943,287)
STEPS = {'T1':1350,'T2':1500}


def features(task,arm):
    mode = 'level' if arm=='jitter' else arm
    return OUT/f'{task}_{mode}.npz'


def tensors(task,arm,channels):
    with np.load(features(task,arm)) as d:
        assert np.array_equal(d['ids'],np.load(BASE/f'{task}_motion.npz')['ids'])
        def load(k):
            return torch.tensor(d[k][:,:,:,:channels],device=DEV)
        x = load('clean')
        return x, load('aug') if arm!='level' else None


def apply_noise(clean, noisy, ix):
    if noisy is None:
        return clean[ix]
    alpha = torch.rand(len(ix),1,1,1,device=DEV).mul_(1.35).clamp_max_(1)
    return torch.lerp(clean[ix],noisy[ix],alpha)


def rec_parts(s,f):
    if not f.startswith('strict'):
        return (*splits(s)[f],s.labels)
    _,train,val,classes = next(r for r in participant_splits(s.train) if r[0]==f)
    y = np.searchsorted(classes,s.labels)
    y[~np.isin(s.labels,classes)] = -1
    return train,train,val,y


def text_parts(a,b,sp,former,f):
    fit,val = sp[f.replace('strict','group')]
    bank = former if f=='retro' else np.arange(len(b))
    if f.startswith('strict'):
        held = set(a.iloc[val].participant_id)
        bank = bank[~b.iloc[bank].participant_id.isin(held).to_numpy()]
        assert held.isdisjoint(a.iloc[fit].participant_id) and held.isdisjoint(b.iloc[bank].participant_id)
    bank = bank[b.iloc[bank].sign.map(lambda w:len(norm(w).split())==1).to_numpy()]
    return fit,bank,val


def setup(track,f,arm,seed,net,train,bank,val,mu,sd):
    assert not set(train)&set(val)
    if track=='T2':
        assert not set(bank)&set(val)
    steps = STEPS[track]
    peak = .0018 if track=='T1' else .00125
    opt = torch.optim.AdamW(net.parameters(),lr=peak,weight_decay=.02 if track=='T1' else .025)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,peak,total_steps=steps,pct_start=.065 if track=='T1' else .08,
                                             div_factor=6 if track=='T1' else 8,final_div_factor=20 if track=='T1' else 30)
    info = dict(track=track,split=f,arm=arm,seed=seed,steps=steps)
    LOG.add('fit',**info,device=DEV,n=len(train),bank=len(bank),queries=len(val),source=digest(__file__))
    start = time.monotonic()
    def step_once(loss,step):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.5 if track=='T1' else 2.,error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step%150==0 or step==1:
            LOG.add('loss',**info,step=step,value=loss.item())
    def finish(**extra):
        path = checkpoint(track,f,arm,seed)
        state = dict(model=net.state_dict(),train=train,bank=bank,val=val,mu=mu,sd=sd,**info,**extra)
        torch.save(state,path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        LOG.add('done',**info,path=path.name,sha256=digest(path),seconds=time.monotonic()-start)
        print('saved',path.name,round(time.monotonic()-start,1),flush=True)
    return step_once,finish


def checkpoint(track,f,arm,seed):
    return OUT/f'{track}_{f}_{arm}_{seed}.pt'


def train_rec(s,arm,f,seed,raw,aug,alignment=None):
    train,bank,val,labels = rec_parts(s,f)
    torch.manual_seed(seed)
    _,labs = np.unique(labels[train],return_inverse=True)
    idx = torch.tensor(episodes(np.arange(len(train)),labs,seed,STEPS['T2']),device=DEV)
    y = torch.tensor(labs,device=DEV)
    mu = raw[train,0].mean((0,1))
    sd = raw[train,0].std((0,1)).clamp_min(.035)
    normalize = lambda z: ((z[train]-mu)/sd).clamp(-5,5)
    tx = normalize(raw)
    noisy = normalize(aug) if aug is not None else None
    net = Dense().to(DEV)
    advance,finish = setup('T2',f,arm,seed,net,train,bank,val,mu,sd)
    known = torch.zeros(len(train),dtype=torch.bool,device=DEV)
    memory = tx.new_zeros((len(train),256))
    truth = torch.arange(96,device=DEV)
    def contrast(logits):
        return .5*(F.cross_entropy(logits,truth)+F.cross_entropy(logits.T,truth))
    for step,ix in enumerate(idx,1):
        v = apply_noise(tx,noisy,ix)
        xn,clean,mask = augment(v[:,0],v[:,1])
        g,h,z = net(xn)
        a,b = g.chunk(2)
        loss = contrast(a@b.T/.08)+.60*contrast(match(*h.chunk(2))/.07)
        loss += .5*negative_loss(g,y,memory,known,ix)
        err = F.smooth_l1_loss(net.rebuild(z),clean[:,:,:144],reduction='none')
        loss += 1.5*(err.mean(-1)*mask).sum()/mask.sum()
        if alignment is not None and step%4==0:
            loss = loss + alignment(step,*z.chunk(2),truth)
        advance(loss,step)
        with torch.no_grad():
            for ii,gg in zip(ix.chunk(2),g.chunk(2)):
                memory[ii] = F.normalize(.35*memory[ii]+.65*gg,dim=1)
                known[ii] = True
    finish()


def train_text(t,arm,f,seed,raw,aug,isolated,durations,alignment=None):
    a,b,_,sp,former = t
    fit,bank,val = text_parts(a,b,sp,former,f)
    torch.manual_seed(seed)
    labels = b.iloc[bank].sign.map(norm).tolist()
    phrases = [norm(text).split() for text in a.iloc[fit].phrase]
    vocab = sorted(set(labels)|{w for p in phrases for w in p})
    lookup = {w:j for j,w in enumerate(vocab)}
    ids = torch.tensor([lookup[w] for w in labels],device=DEV)
    targets,ln = make_target(phrases,lookup)
    query = val if f!='test' else np.arange(len(a),len(raw))
    reg = Ridge(alpha=.5).fit(np.log1p(durations[fit,None]),ln.cpu().numpy())
    estimate = reg.predict(np.log1p(durations[query,None])).clip(2,N)
    mu = raw[fit,0].mean((0,1))
    sd = raw[fit,0].std((0,1)).clamp_min(.035)
    normalize = lambda z: ((z-mu)/sd).clamp(-5,5)
    tx = normalize(raw[fit])
    noisy = normalize(aug[fit]) if aug is not None else None
    gallery = normalize(isolated[bank])
    net = SegmentTranslator(len(vocab),True).to(DEV)
    advance,finish = setup('T1',f,arm,seed,net,fit,bank,val,mu,sd)
    order = torch.tensor(np.random.default_rng(seed).integers(len(fit),size=(STEPS['T1'],32)),device=DEV)
    for step,ix in enumerate(order,1):
        view = apply_noise(tx,noisy,ix)
        seq = torch.lerp(view[:,0],view[:,1],torch.rand(len(ix),1,1,device=DEV)*.65)
        syn,sy,align = synthetic(gallery,ids,16,True)
        xx,_ = distort(seq)
        ss,aligned = distort(syn,align)
        h,clock = net.encode(torch.cat([xx,ss]))
        target = torch.cat([targets[ix],sy])
        k = (target!=-100).sum(1)
        logits = net.decode(h,clock,k)
        ce = F.cross_entropy(logits.transpose(1,2),target,label_smoothing=.055,reduction='none')
        loss = ce[:32].sum()/k[:32].sum()+.45*ce[32:].sum()/k[32:].sum()
        if alignment is not None and step%4==0:
            # Keep the baseline sampler and dropout stream paired with the control.
            with torch.random.fork_rng(devices=[seq.device] if seq.is_cuda else []):
                second,_ = net.encode(distort(seq)[0])
            loss = loss + alignment(step,h[:32],second,ix)
        advance(loss+3.*(clock[32:]-aligned).abs().mean(),step)
    finish(words=vocab,estimate=estimate)


def run(track,stage):
    screening = stage=='screen'
    arms = ARMS if screening else [read(track+'_choice.json')['arm']]
    cases = [(f,943) for f in FOLDS[:2]] if screening else [
        (f,seed) for f in FOLDS+['retro','test'] for seed in SEEDS]
    s = suite() if track=='T2' else None
    if not screening:
        cases.extend([('strict'+str(i),943) for i in range(5 if track=='T1' else 4)])
        if track=='T2':
            cases.extend([('novel'+str(i),943) for i in range(5)])
    for arm in arms:
        if track=='T1':
            raw,aug = tensors(track,arm,328)
            with np.load(features('T2',arm)) as d:
                isolated = torch.tensor(d['clean'][:,0],device=DEV)
            args = (raw,aug,isolated,np.load(BASE/'T1_motion.npz')['info'][:,0])
            train,meta = train_text,tables()
        else:
            args = tensors(track,arm,288)
            train,meta = train_rec,s
        for f,seed in cases:
            p = checkpoint(track,f,arm,seed)
            if p.exists():
                continue
            train(meta,arm,f,seed,*args)
        del args


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('track',choices=['T1','T2'])
    p.add_argument('stage',choices=['screen','confirm'])
    args=p.parse_args()
    run(args.track,args.stage)
