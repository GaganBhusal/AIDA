"""Novel-class transfer audit. No recording from a query class trains the encoder."""
import json
import torch
import numpy as np
from transfer_match import fit_one,TupleNet,match,DEVICE
from transfer_data import OUT,OLD,log,rec,digest,metrics
from score_finals_alignment import relative
from types import SimpleNamespace

def class_folds(labels):
    rng=np.random.default_rng(8613)
    classes=np.where(np.bincount(labels)>1)[0]
    for k,held in enumerate(np.array_split(rng.permutation(classes),5)):
        training=np.flatnonzero(~np.isin(labels,held))
        support=[];valid=[]
        for cls in held:
            indices=rng.permutation(np.flatnonzero(labels==cls))
            support.append(indices[0]);valid.extend(indices[1:])
        bank=np.r_[training,support]
        assert set(labels[valid]).isdisjoint(labels[training])
        assert not set(bank)&set(valid) and len(np.unique(labels[bank]))==len(np.unique(labels))
        yield 'novel'+str(k),training,bank,np.array(valid)

def run():
    s=rec()
    data=np.load(OLD/'T2_inputs.npz')
    x=torch.tensor(data['x'][:len(s.labels),:,:361],device=DEVICE)
    rows={}
    # The training wrapper only gets non-query classes with contiguous IDs.
    for f,train,bank,val in class_folds(s.labels):
        _,ids=np.unique(s.labels[train],return_inverse=True)
        modes=['global','tuples','drop','full']
        for mode in modes:
            ck=OUT/f'{f}_{mode}_42.pt'
            if not ck.exists():
                subset=SimpleNamespace(splits={f:(np.arange(len(train)),np.array([],dtype=int))},labels=ids)
                fit_one(subset,x[train],f,mode,42,encoder_only=True)
            state=torch.load(ck,map_location=DEVICE,weights_only=False)
            assert np.array_equal(state['fit'],np.arange(len(train)))
            model=TupleNet(mode).to(DEVICE)
            model.load_state_dict(state['model']);model.eval()
            with torch.no_grad():
                g,h=model(((x-state['mean'])/state['sd']).clamp(-5,5))
                glob=(g[val]@g[bank].T).cpu().numpy()
                loc=glob if h is None else torch.cat([match(part,h[bank]) for part in h[val].split(12)]).cpu().numpy()
            def reduce(z):
                out=np.full((len(s.mapping),len(val)),-np.inf,dtype='f')
                np.maximum.at(out,s.labels[bank],z.T)
                assert np.isfinite(out).all()
                return relative(out.T)
            scores=.55*reduce(glob)+.45*reduce(loc)
            dest=OUT/f'{f}_eval_{mode}.npz'
            np.savez(dest,train=train,bank=bank,val=val,scores=scores)
            row=metrics(s,val,scores)
            log.add('unseen',split=f,model=mode,sha256=digest(dest),**row)
            rows.setdefault(mode,{})[f]=row
            print(f,mode,row,flush=True)
        combo=np.mean([np.load(OUT/f'{f}_eval_{mode}.npz')['scores'] for mode in modes],0)
        rows.setdefault('combined',{})[f]=metrics(s,val,combo)
        (OUT/'unseen.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
