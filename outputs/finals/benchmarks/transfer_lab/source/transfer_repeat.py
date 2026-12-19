"""Audit novel text, word hits and consistency under an independent initialization."""
from collections import Counter
import json
import numpy as np
from scipy.special import softmax
from transfer_data import OUT,STREAM,DATA,log,tables,norm,digest
from aida_nsl.training.metrics import compute_track1_metrics

def vote(files):
    words=[d['words'] for d in files]
    ids=[d['token'] for d in files]
    prob=[softmax(d['logits'],axis=-1) for d in files]
    lengths=files[0]['estimate'].round().astype(int)
    out=[]
    for i,k in enumerate(lengths):
        seq=[]
        for j in range(k):
            dist=Counter()
            for voc,ix,p in zip(words,ids,prob):
                for w,q in zip(voc[ix[i,j]],p[i,j]):dist[w]+=float(q)
            if seq:dist[seq[-1]]*=.2
            seq.append(dist.most_common(1)[0][0])
        out.append(' '.join(seq))
    return out

def inspect_text(pred,ref,bank):
    lib=set(map(norm,bank))
    words=set(' '.join(lib).split())
    new=correct=exact=adjacent=0
    for p,r in zip(pred,ref):
        pw=norm(p).split()
        novel=[w for w in pw if w not in words]
        new+=len(novel)
        correct+=sum((Counter(novel)&Counter(norm(r).split())).values())
        exact+=int(norm(p)==norm(r))
        adjacent+=int(any(w==v for w,v in zip(pw,pw[1:])))
    return dict(new_words=new,matched_new_words=correct,exact=exact,adjacent=adjacent,
                novel=sum(norm(p) not in lib for p in pred),unique=len(set(pred)),length=np.mean([len(p.split()) for p in pred]))

def run():
    from stream_evaluate import components,metric_stats
    a,b,frame,splits,former=tables()
    stats={}
    comparisons=[('generate','old_speed'),('paired','old_speed'),('paired','prior'),('spot_context','prior'),
                 ('gen_synth','gen_text'),('gen_dictionary','gen_text'),('hybrid','prior')]
    rng=np.random.default_rng(8743);boots={k:[] for k in comparisons}
    for f,(fit,v) in splits.items():
        if f.startswith('group'):continue
        path=OUT/f'{f}_translations.json'
        pred=json.loads(path.read_text())
        files=[]
        for seed in [42,137]:
            modes=['text','dictionary','synth']
            parts=[np.load(OUT/f'{f}_slots_{m}_{seed}.npz') for m in modes]
            assert all(np.array_equal(d['fit'],fit) and np.array_equal(d['val'],v) for d in parts)
            if seed==42:
                assert vote(parts)==pred['generate']
            else:
                pred['generate_137']=vote(parts)
                for tag,d in zip(modes,parts):pred['gen_'+tag+'_137']=d['pred'].tolist()
            files+=parts
        pred['paired']=vote(files)
        pred['old_speed']=json.loads((STREAM/f'{f}_speed_s42.json').read_text())
        source=a.iloc[fit].phrase.tolist()
        ref=a.iloc[v].phrase.tolist() if f!='test' else ['']*len(v)
        for m,txt in pred.items():
            assert len(txt)==len(v) and all(t.strip() for t in txt)
            r=inspect_text(txt,ref,source)
            if f!='test':r.update(compute_track1_metrics(txt,ref,data_dir=DATA))
            else:
                for k in ['matched_new_words','exact']:r.pop(k)
            stats.setdefault(m,{})[f]=r
        if f.startswith('fold'):
            n=len(v)
            weights=rng.multinomial(n,np.ones(n)/n,size=3000)
            summaries={}
            for m in set(sum(([x,y] for x,y in comparisons),[])):
                z=components(pred[m],ref)
                assert np.isclose(metric_stats(z.sum(0,keepdims=True),n)[0],stats[m][f]['t1_score'])
                summaries[m]=metric_stats(weights@z,n)
            for k in comparisons:boots[k].append(summaries[k[0]]-summaries[k[1]])
        (OUT/f'{f}_extended.json').write_text(json.dumps(pred,ensure_ascii=False))
    for m,r in stats.items():
        rows=[r['fold'+str(i)] for i in range(5)]
        r['mean']=np.mean([t['t1_score'] for t in rows])
        r['totals']={k:sum(t[k] for t in rows) for k in ['new_words','matched_new_words','novel','adjacent','exact']}
        print(m,round(r['mean'],5),round(r['retro']['t1_score'],5),r['totals'],flush=True)
    diffs={}
    for (x,y),arr in boots.items():
        lo,hi=np.quantile(np.mean(arr,0),[.025,.975])
        diffs[x+' vs '+y]=[stats[x]['mean']-stats[y]['mean'],lo,hi]
    dest=OUT/'generation.json'
    dest.write_text(json.dumps(dict(scores=stats,changes=diffs),indent=2))
    log.add('validation',track='T1',sha256=digest(dest),intervals=diffs)
if __name__=='__main__':run()
