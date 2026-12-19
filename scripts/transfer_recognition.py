"""Compare the same models in every split and audit hand-visibility failures."""
import json
import numpy as np
from transfer_data import OUT,OLD,log,rec,metrics,baseline,digest
from transfer_match import MODES
from score_finals_alignment import relative

def visibility(s,f):
    fit,v=s.splits[f]
    raw=np.load(OUT/'recognition_quality.npz')
    assert np.array_equal(raw['ids'],np.load(OLD/'T2_inputs.npz')['ids'])
    one=raw['x'][:,4:6].min(1)==0
    match=np.array([np.any((s.labels[fit]==s.labels[i]) & (one[i]==one[fit])) for i in v])
    return one[v],match

def scores(s,f,seeds):
    fit,v=s.splits[f]
    core,base=baseline(f,v)
    ret={'common':core,'previous':base}
    for mode in MODES:
        parts=[]
        for seed in seeds:
            path=OUT/f'{f}_{mode}_{seed}.npz'
            if not path.exists():
                if seed==42 or mode in ('global','drop','tuples','full'):raise FileNotFoundError(path)
                continue
            r=np.load(path)
            assert np.array_equal(r['valid'],v) and np.array_equal(r['fit'],fit)
            val=r['scores']
            ret[mode+'_'+str(seed)]=val
            parts.append(val)
        ret[mode]=np.mean(parts,0)
    ret['relations']=np.mean([ret[m] for m in ['tuples','drop','full']],0)
    ret['all_aug']=np.mean([ret[m] for m in ['tuples','drop','full','global','style','right','erase','erase_style']],0)
    for model in ['relations','all_aug','full','drop','tuples','global','right','erase_style']:
        ret['common+'+model]=core/4+ret[model]
        ret['previous+'+model]=base/(5 if f in ('test','retro','fold0','fold1') else 4)+ret[model]
    return ret

def analyze(seeds):
    s=rec()
    out={}
    for f,(fit,v) in s.splits.items():
        z=scores(s,f,seeds)
        if f=='test':continue
        one,match=visibility(s,f)
        for m,t in z.items():
            p=t.argmax(1);y=s.labels[v]
            rank=1+(t>t[np.arange(len(y)),y,None]).sum(1)
            row=metrics(s,v,t)
            row.update(mismatch=int((~match).sum()),mismatch_ok=int(((p==y)&~match).sum()),
                       top20_mismatch=int(((rank<=20)&~match).sum()),one=int(one.sum()),
                       one_ok=int(((p==y)&one).sum()),two_ok=int(((p==y)&~one).sum()))
            out.setdefault(m,{})[f]=row
    for m,rows in out.items():
        avg=lambda k:np.mean([rows['fold'+str(i)][k] for i in range(5)])
        print(m,*[round(z,5) for z in (avg('score'),avg('top5'),avg('top20'),rows['retro']['score'])],
              sum(rows['fold'+str(i)]['mismatch_ok'] for i in range(5)),rows['retro']['mismatch_ok'],flush=True)
    (OUT/f'recognition_{len(seeds)}.json').write_text(json.dumps(out,indent=2))
    log.add('recognition_audit',seeds=seeds,models=len(out),sha256=digest(OUT/f'recognition_{len(seeds)}.json'))
if __name__=='__main__':
    import sys
    analyze([42] if 'pilot' in sys.argv else [42,137,2026])
