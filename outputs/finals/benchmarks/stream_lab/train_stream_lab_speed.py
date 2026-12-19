"""Controlled study of lexical pretraining and sequence augmentation on Track 1."""
import argparse
from collections import Counter
from pathlib import Path
import json
import hashlib
import traceback
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stream_data import OUT,LOG,DATA,T,SPLITS,tables,dictionary,norm,digest
from stream_model import MotionEncoder, SentenceModel, augment, valid_mask, choose_bank
from aida_nsl.training.metrics import compute_track1_metrics

# Every recipe has its own encoder after initialization. No Track 2 model is loaded or modified.
ARMS = {
 'scratch': ('none','none','none'),
 'all': ('all','none','none'),
 'shared': ('shared','none','none'),
 'matched': ('matched','none','none'),
 'speed': ('shared','speed','none'),
 'mask': ('shared','mask','none'),
 'occlusion': ('shared','occlusion','none'),
 'combined': ('shared','combined','none'),
 'splice': ('shared','splice','none'),
 'ctc_all': ('shared','combined','full'),
 'ctc_shared': ('shared','combined','shared'),
 'all_mask': ('all','mask','none'),
 'all_combined': ('all','combined','none'),
 'weighted': ('weighted','none','none'),
 'weighted_speed': ('weighted','speed','none'),
 'scratch_combined': ('none','combined','none'),
 'all_speed': ('all','speed','none'),
}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PRE = 240
STEPS = 420


def pad(rows):
    return nn.utils.rnn.pad_sequence([torch.tensor(r,dtype=torch.long) for r in rows],batch_first=True).to(DEVICE)


def pretrain(x,n,idx,labels,path,fold,mode,seed,shared):
    if path.exists():
        ck = torch.load(path,map_location=DEVICE,weights_only=False)
        assert np.array_equal(ck['bank'],idx) and ck['steps']==PRE
        return ck['encoder']
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = MotionEncoder().to(DEVICE)
    values,y = np.unique(labels,return_inverse=True)
    classifier = nn.Linear(256,len(values),bias=False).to(DEVICE)
    opt = torch.optim.AdamW([*enc.parameters(),*classifier.parameters()],lr=.002,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,PRE,eta_min=.00015)
    bank = x[idx]; lengths = n[idx]
    targets = torch.as_tensor(y.copy(),device=DEVICE)
    order = torch.tensor(np.concatenate([rng.permutation(len(idx)) for _ in range(PRE*64//len(idx)+1)])[:PRE*64].reshape(PRE,64),device=DEVICE)
    if mode=='weighted':
        # Preserve all classes. Replace half the draws by training-vocabulary signs.
        relevant = np.flatnonzero(np.isin(labels,list(shared)))
        assert 0<len(relevant)<len(labels)
        order[:,32:] = torch.tensor(rng.choice(relevant,size=(PRE,32)),device=DEVICE)
    LOG.add('pretrain',model=mode,split=fold,seed=seed,steps=PRE,sources=len(idx),classes=len(values),
            bank_hash=hashlib.sha256(idx.tobytes()).hexdigest(),shot_hist=dict(Counter(map(int,np.bincount(y)))))
    for step,ix in enumerate(order):
        aug,ln = augment(bank[ix],lengths[ix],'combined')
        z,m = enc(aug,ln)
        pooled = torch.cat([z.sum(1)/ln[:,None],z.masked_fill(~m[:,:,None],-1e4).amax(1)],1)
        logits = 22*(F.normalize(pooled)@F.normalize(classifier.weight).T)
        loss = F.cross_entropy(logits,targets[ix],label_smoothing=.03)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(enc.parameters(),2.)
        opt.step()
        schedule.step()
        if step in [0,119,PRE-1]:
            LOG.add('pre_loss',model=mode,split=fold,seed=seed,step=step+1,loss=float(loss.detach()))
    torch.save(dict(encoder=enc.state_dict(),bank=idx,steps=PRE,seed=seed),path)
    LOG.add('pretrained',model=mode,split=fold,seed=seed,sha256=digest(path))
    return enc.state_dict()


def splice(x,n,phrases,rng):
    # Do not truncate a sentence or its reference. Concatenate only pairs that fit.
    length = n.cpu().numpy()
    i,j = np.where((length[:,None]+length[None,:]<=T)&~np.eye(len(length),dtype=bool))
    picks = rng.choice(len(i),size=min(768,len(i)),replace=False)
    a,b = i[picks],j[picks]
    times = torch.arange(T,device=x.device)[None,:]
    second = (times-n[a,None]).clamp_min(0)
    other = x[torch.tensor(b,device=x.device)[:,None],second]
    result = torch.where((times<n[a,None])[:,:,None],x[a],other)
    return torch.cat([x,result]),torch.cat([n,n[a]+n[b]]),phrases+[phrases[l]+' '+phrases[r] for l,r in zip(a,b)]


def train(x,n,fit,valid,phrases,shared,state,arm,fold,seed,mean,sd):
    src,aug,align = ARMS[arm]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    started = time.monotonic()
    words = ['<pad>','<bos>','<eos>','<unk>']+sorted(set(' '.join(phrases).split()))
    lookup = {w:i for i,w in enumerate(words)}
    net = SentenceModel(len(words)).to(DEVICE)
    if state is not None:
        net.encoder.load_state_dict(state)
    bank,ln = x[fit],n[fit]
    order = rng.integers(len(fit),size=(STEPS,32))
    if aug=='splice':
        bank,ln,phrases = splice(bank,ln,phrases,rng)
        order[:,-6:] = rng.integers(len(fit),len(bank),size=(STEPS,6))
    order = torch.tensor(order,device=DEVICE)
    y = pad([[1]+[lookup[w] for w in p.split()]+[2] for p in phrases])
    # Filtering applies only to the auxiliary target. Decoder always receives every word.
    text = [[lookup[w] for w in p.split() if align!='shared' or w in shared] for p in phrases]
    ct = pad(text); cl = (ct!=0).sum(1)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00005)
    LOG.add('fit',track='T1',model=arm,split=fold,seed=seed,steps=STEPS,batch=32,lr=.002,recipe=ARMS[arm],
            n_train=len(fit),n_splices=len(bank)-len(fit),vocab=len(words),aux_words=int(cl.sum()) if align!='none' else 0,
            full_tokens=int((y>=4).sum()),parameters=sum(p.numel() for p in net.parameters()))
    for step,ix in enumerate(order):
        seq,lens = augment(bank[ix],ln[ix],aug)
        z,m,h = net.encode(seq,lens)
        ids = y[ix]
        logits,_ = net.decode(z,m,h,ids[:,:-1])
        loss = F.cross_entropy(logits.transpose(1,2),ids[:,1:],ignore_index=0,label_smoothing=.06)
        if align!='none':
            a = net.align(z).log_softmax(-1).transpose(0,1)
            lengths = cl[ix]
            cost = F.ctc_loss(a,ct[ix],lens,lengths,blank=0,zero_infinity=True,reduction='none')
            cost = ((cost/lengths.clamp_min(1))*(lengths>0)).sum()/(lengths>0).sum().clamp_min(1)
            loss = loss+.12*cost
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        sched.step()
        if step in [0,139,279,STEPS-1]:
            LOG.add('loss',track='T1',model=arm,split=fold,seed=seed,step=step+1,loss=float(loss.detach()))
    pred = net.generate(x[valid],n[valid],words)
    assert len(pred)==len(valid) and all(p.strip() for p in pred)
    path = OUT/f'{fold}_{arm}_s{seed}.pt'
    torch.save(dict(model=net.state_dict(),words=words,mean=mean,sd=sd,fit=fit,valid=valid,
                    steps=STEPS,arm=arm,seed=seed),path)
    path.with_suffix('.json').write_text(json.dumps(pred,ensure_ascii=False))
    LOG.add('trained',model=arm,split=fold,seed=seed,path=str(path),seconds=round(time.monotonic()-started,3),
            sha256=digest(path),unique=len(set(pred)),max_repeat=max(Counter(pred).values()))
    return pred


def run(args):
    a,b,frame,splits,former = tables()
    data = np.load(OUT/'streams.npz')
    assert np.array_equal(data['ids'],frame.sequence_id.to_numpy(dtype=str))
    raw = torch.from_numpy(data['x']).to(DEVICE)
    n = torch.as_tensor(data['lengths'],device=DEVICE)
    labels = b.sign.map(norm).to_numpy()
    for fold in args.splits:
        fit,valid = splits[fold]
        phrases = [norm(p) for p in a.iloc[fit].phrase]
        available = former if fold=='retro' else np.arange(len(b))
        exact,shared,stats = dictionary(phrases,labels[available])
        ref = raw[fit][valid_mask(n[fit],T)]
        mean,sd = ref.mean(0),ref.std(0).clamp_min(.035)
        x = ((raw-mean)/sd).clamp(-5,5)*valid_mask(n,T)[:,:,None]
        LOG.add('split',track='T1',split=fold,n_fit=len(fit),n_valid=len(valid),coverage=stats,
                split_hash=hashlib.sha256(fit.tobytes()+valid.tobytes()).hexdigest())
        for seed in args.seeds:
            states = {'none':None}
            for arm in args.arms:
                out = OUT/f'{fold}_{arm}_s{seed}.json'
                if args.resume and out.exists():
                    assert out.with_suffix('.pt').exists()
                    LOG.add('reuse',model=arm,split=fold,seed=seed)
                    continue
                mode = ARMS[arm][0]
                if mode not in states:
                    idx = choose_bank(labels,available,exact,'all' if mode=='weighted' else mode,seed)
                    assert set(idx)<=set(available) and not set(idx+len(a)).intersection(valid)
                    states[mode] = pretrain(x,n,idx+len(a),labels[idx],OUT/f'{fold}_pre_{mode}_{seed}.pt',fold,mode,seed,shared)
                pred = train(x,n,fit,valid,phrases,shared,states[mode],arm,fold,seed,mean,sd)
                if fold!='test':
                    refs = a.iloc[valid].phrase.tolist()
                    metrics = compute_track1_metrics(pred,refs,data_dir=DATA)
                    LOG.add('score',track='T1',model=arm,split=fold,seed=seed,score=metrics['t1_score'],metrics=metrics,
                            shuffled=compute_track1_metrics(pred,refs[1:]+refs[:1],data_dir=DATA)['t1_score'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits',nargs='+',default=SPLITS)
    parser.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    LOG.add('start',stage='training',args=vars(args),device=str(DEVICE),code=digest(__file__),
            model_hash=digest('scripts/stream_model.py'),torch=str(torch.__version__))
    try:
        run(args)
        LOG.add('finish',stage='training')
    except BaseException:
        LOG.add('failure',stage='training',error=traceback.format_exc())
        raise
