"""Exclude entire participants from every training source, then evaluate supported labels."""
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
import torch
import transfer_match as prior
from deep_data import OUT,PREV,OLD,DATA,LOG,GROUPS,data,suite,tables,digest
from deep_rec import DEV,fit
from deep_text import fit_one
from transfer_data import metrics
from score_finals_alignment import relative
from aida_nsl.training.metrics import compute_track1_metrics

def participant_splits(b):
    ids=b.participant_id.to_numpy()
    labels=b.label_id.to_numpy()
    for k,person in enumerate(b.participant_id.value_counts().index):
        train=np.flatnonzero(ids!=person)
        classes=np.unique(labels[train])
        val=np.flatnonzero((ids==person)&np.isin(labels,classes))
        if len(val)<10:continue
        assert set(ids[val]).isdisjoint(ids[train]) and set(labels[val])<=set(classes)
        yield 'strict'+str(k),train,val,classes

def strict_text():
    a,b,_,splits,former=tables()
    raw=data('T1');other=data('T2')
    arrays=(a,b,splits,former,torch.tensor(raw['x'],device=DEV),torch.tensor(raw['motion'],device=DEV),
            torch.tensor(other['x'][:len(b)],device=DEV),raw['info'][:,0])
    mode=json.loads((OUT/'T1_selection.json').read_text())['model']
    stats={};text=[];refs=[];control=[]
    for k,group in enumerate(GROUPS):
        f='strict'+str(k)
        train,val=splits[group]
        splits[f]=train,val
        fit_one(f,mode,943,arrays)
        d=np.load(OUT/f'T_{f}_{mode}_943.npz')
        held=set(a.iloc[val].participant_id)
        assert held.isdisjoint(a.iloc[train].participant_id) and held.isdisjoint(b.iloc[d['bank']].participant_id)
        ref=a.iloc[val].phrase.tolist()
        pred=d['pred'].tolist()
        ordinary=np.load(OUT/f'T_{group}_{mode}_943.npz')['pred'].tolist()
        stats[group]=dict(n=len(ref),isolated_count=len(d['bank']),strict=compute_track1_metrics(pred,ref,data_dir=DATA),
                          ordinary=compute_track1_metrics(ordinary,ref,data_dir=DATA))
        refs+=ref;text+=pred;control+=ordinary
    stats['pooled']=dict(n=len(refs),strict=compute_track1_metrics(text,refs,data_dir=DATA),
                         ordinary=compute_track1_metrics(control,refs,data_dir=DATA))
    (OUT/'strict_T1.json').write_text(json.dumps(stats,indent=2))
    print('Strict T1',stats['pooled'],flush=True)

@torch.no_grad()
def score_prior(path,x,train,val,labels):
    state=torch.load(path,map_location=DEV,weights_only=False)
    assert np.array_equal(state['fit'],train)
    model=prior.TupleNet('tuples').to(DEV)
    model.load_state_dict(state['model']);model.eval()
    features=((x-state['mean'])/state['sd']).clamp(-5,5)
    g,h=model(features)
    scores=g[val]@g[train].T
    local=torch.cat([prior.match(sub,h[train]) for sub in h[val].split(16)])
    def reduce(z):
        out=np.full((len(np.unique(labels[train])),len(val)),-np.inf,dtype='f')
        np.maximum.at(out,labels[train],z.cpu().numpy().T)
        assert np.isfinite(out).all()
        return relative(out.T)
    return .55*reduce(scores)+.45*reduce(local)

def strict_rec():
    s=suite();d=data('T2')
    x,phase=[torch.tensor(d[k][:,:,:288],device=DEV) for k in ['x','motion']]
    original=np.load(OLD/'T2_inputs.npz')
    assert np.array_equal(original['ids'],d['ids'])
    old=torch.tensor(original['x'][:len(s.labels),:,:361],device=DEV)
    prior.OUT=OUT;prior.log=LOG
    stats={};mode=json.loads((OUT/'T2_selection.json').read_text())['model']
    for name,train,val,classes in participant_splits(s.train):
        # Remap only supported classes. Unused rows get a sentinel and are never sampled.
        labels=np.searchsorted(classes,s.labels)
        labels[~np.isin(s.labels,classes)]=-1
        local=SimpleNamespace(labels=labels,splits={name:(train,val)},mapping=classes,metric=s.metric)
        base=OUT/f'{name}_tuples_943.pt'
        if not base.exists():prior.fit_one(local,old,name,'tuples',943,450,encoder_only=True)
        old_score=score_prior(base,old,train,val,labels)
        fit(local,name,mode,943,x,phase,partition=(train,train,val))
        new_score=np.load(OUT/f'R_{name}_{mode}_943.npz')['scores']
        predfile=OUT/f'{name}_rec_check.npz'
        np.savez(predfile,train=train,val=val,classes=classes,reference=old_score,new=new_score)
        rows={m:metrics(local,val,score) for m,score in [('previous_tuple',old_score),('new',new_score),
                                                           ('average',.5*(old_score+new_score))]}
        stats[name]=dict(n=len(val),labels=len(classes),scores=rows)
        LOG.add('strict_rec',split=name,sha256=digest(predfile),**stats[name])
        print(name,stats[name],flush=True)
    (OUT/'strict_T2.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    import sys
    if 'recognition' in sys.argv:strict_rec()
    else:strict_text()
