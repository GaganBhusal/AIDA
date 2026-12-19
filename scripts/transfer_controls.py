"""Keep estimated sentence length fixed while breaking the pairing of motion and text."""
from collections import defaultdict
import json
import numpy as np
from transfer_data import OUT,log,tables,digest
from stream_evaluate import components,metric_stats,score

def control():
    a,b,frame,splits,former=tables()
    rng=np.random.default_rng(721)
    rows={}
    for f,(fit,v) in splits.items():
        if f.startswith('group') or f=='test':continue
        ref=a.iloc[v].phrase.tolist()
        texts=json.loads((OUT/f'{f}_paths.json').read_text())['ordered']
        bins=defaultdict(list)
        for i,t in enumerate(texts):bins[len(t.split())].append(i)
        idx=np.array([i for group in bins.values() if len(group)>1 for i in group])
        base=score([texts[i] for i in idx],[ref[i] for i in idx])
        draws=[]
        for group in bins.values():
            if len(group)<2:continue
            pair=np.stack([components([texts[j] for j in group],[ref[i]]*len(group)) for i in group])
            orders=[]
            for _ in range(300):
                order=rng.permutation(len(group))
                perm=np.empty_like(order)
                perm[order]=np.roll(order,1)
                assert (perm!=np.arange(len(order))).all()
                orders.append(perm)
            draws.append(pair[np.arange(len(group))[None,:],np.stack(orders)].sum(1))
        z=metric_stats(sum(draws),len(idx))
        rows[f]=dict(n=len(idx),actual=base,mean_swapped=float(z.mean()),high_swapped=float(np.quantile(z,.975)))
    dest=OUT/'length_control.json'
    dest.write_text(json.dumps(rows,indent=2))
    log.add('length_control',sha256=digest(dest),draws=300)
    print(rows)
if __name__=='__main__':control()
