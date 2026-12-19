"""Motion-conditioned sentence ranking, generation and edits with split-local supervision."""
from collections import Counter
from functools import lru_cache
import json
import numpy as np
from scipy.special import softmax
from transfer_data import OUT,STREAM,OLD,DATA,log,tables,norm,digest
from aida_nsl.training.metrics import compute_track1_metrics,load_official_metric_module
METRIC=load_official_metric_module(DATA)
def scale(a):
    return (a-a.mean(1,keepdims=True))/np.maximum(1.e-5,a.std(1,keepdims=True))

def select(z,indices):
    return np.take_along_axis(z,indices,axis=1)

def lexical(rows,source):
    vocab={w:j for j,w in enumerate(source['words'])}
    conf=source['score']
    # Compare evidence to each query's other candidates, without looking at any test labels.
    z=scale(conf)
    features=[]
    for text in rows:
        w=[vocab[x] for x in norm(text).split() if x in vocab]
        if not w:
            features.append(np.zeros(len(z)))
        else:
            features.append(np.clip(z[:,w]-1.,0,5).sum(1)/np.sqrt(len(text.split())))
    return np.stack(features,1)

@lru_cache(maxsize=120000)
def utility(a,b):
    return .5*METRIC._rouge_l(a,b)+.5*METRIC._chrf_plus_plus(a,b)

def risk(sentences,values):
    out=[]
    for text,scores in zip(sentences,values):
        p=softmax(scores*1.35)
        mat=np.array([[utility(a,b) for b in text] for a in text])
        out.append(text[(mat@p).argmax()])
    return out

def edit(text,context,isolated,estimate,extend):
    # Insert a high-scoring missing word in a gap suggested by its visual match.
    pred=[]
    for i,line in enumerate(text):
        words=norm(line).split()
        if len(words)+.45<estimate[i]:
            choices=[]
            for bank,bias in [(context,0.),(isolated,-1.15)]:
                s=bank['score'][i];j=s.argmax()
                w=bank['words'][j]
                if w in words or len(w.split())!=1:continue
                if not extend and bias<0:continue
                choices.append((s[j]+bias,w,bank['pos'][i,j]))
            if choices:
                conf,w,pos=max(choices)
                if conf>-2.7:words.insert(round(len(words)*pos),w)
        pred.append(' '.join(words))
    return pred

def proposals(f,fit,val,a):
    top=np.load(STREAM/f'{f}_shortlist.npz')
    ck=np.load(STREAM/f'{f}_shared_s42.nll.npz')
    assert np.array_equal(top['fit'],fit) and np.array_equal(top['valid'],val)
    indices=ck['indices']
    bank=a.iloc[fit].phrase.to_numpy()
    options=bank[indices]
    original=scale(select(top['elastic'],indices))+.55*scale(ck['values'])
    def choose(scores):return options[np.arange(len(val)),scores.argmax(1)].tolist()
    prev=choose(original)
    assert prev==json.loads((STREAM/f'{f}_rank_shared_s42.json').read_text())
    context=np.load(OUT/f'{f}_context_spot.npz')
    isolated=np.load(OUT/f'{f}_isolated_spot.npz')
    for blob in (context,isolated):
        assert np.array_equal(blob['fit'],fit) and np.array_equal(blob['valid'],val)
    context_score=scale(select(lexical(bank,context),indices))
    isolated_score=scale(select(lexical(bank,isolated),indices))
    pred={'prior':prev,'agreement':json.loads((OLD/f'{f}_Agreement.json').read_text())}
    score_list=[]
    modes=['text','dictionary','synth']
    for mode in modes:
        d=np.load(OUT/f'{f}_slots_{mode}_42.npz')
        assert np.array_equal(d['fit'],fit) and np.array_equal(d['val'],val)
        pred['gen_'+mode]=d['pred'].tolist()
        score_list.append(scale(select(d['scores'],indices)))
        pred['rank_'+mode]=choose(original+.55*score_list[-1])
    estimate=d['estimate']
    lengths=np.array([len(s.split()) for s in bank])[indices]
    duration=-np.minimum(np.abs(lengths-estimate[:,None]),4)
    slots=np.mean(score_list,axis=0)
    pred['duration']=choose(original+.28*duration)
    pred['spot_context']=choose(original+.45*context_score)
    pred['spot_isolated']=choose(original+.45*isolated_score)
    pred['slots']=choose(original+.65*slots)
    combined=original+.55*slots+.32*context_score+.15*isolated_score+.17*duration
    pred['combine']=choose(combined)
    pred['risk']=risk(options,combined)
    pred['edit']=edit(pred['combine'],context,isolated,estimate,False)
    pred['copy']=edit(pred['combine'],context,isolated,estimate,True)
    # A purely generative ensemble. Decode the slot labels by averaging top-k probability mass.
    files=[np.load(OUT/f'{f}_slots_{mode}_42.npz') for mode in modes]
    words=[d['words'] for d in files]
    ids=[w['token'] for w in files];prob=[softmax(w['logits'],axis=-1) for w in files]
    out=[];edited=[];hybrid=[]
    for i,n in enumerate(np.rint(estimate).astype(int)):
        seq=[];confidence=[]
        for j in range(n):
            dist=Counter()
            for voc,ix,p in zip(words,ids,prob):
                for w,q in zip(voc[ix[i,j]],p[i,j]):dist[w]+=float(q)
            if seq:dist[seq[-1]]*=.2
            seq.append(dist.most_common(1)[0][0])
            confidence.append(float(dist[seq[-1]])/len(words))
        out.append(' '.join(seq))
        base=norm(pred['spot_context'][i]).split()
        changed=base.copy()
        if len(base)==n:
            for j,(word,p) in enumerate(zip(seq,confidence)):
                if p>.65 and word not in changed:
                    changed[j]=word
        edited.append(' '.join(changed))
        gap=np.diff(np.sort(combined[i])[-2:])[0]
        hybrid.append(out[-1] if gap<.55 or abs(len(base)-n)>=2 else edited[-1])
    pred['generate']=out
    pred['replace']=edited
    pred['hybrid']=hybrid
    np.savez(OUT/f'{f}_text_evidence.npz',fit=fit,val=val,indices=indices,base=original,slots=slots,
             duration=duration,context=context_score,isolated=isolated_score,score=combined)
    return pred

def evaluate():
    a,b,frame,splits,former=tables()
    stats={};pooled={};refs=[]
    for f,(fit,val) in splits.items():
        pred=proposals(f,fit,val,a)
        path=OUT/f'{f}_translations.json'
        path.write_text(json.dumps(pred,ensure_ascii=False))
        log.add('translations',split=f,sha256=digest(path))
        if f!='test':
            ref=a.iloc[val].phrase.tolist()
            if f.startswith('group'):refs.extend(ref)
        for tag,texts in pred.items():
            assert len(texts)==len(val) and all(t.strip() for t in texts)
            info=dict(unique=len(set(texts)),most=max(Counter(texts).values()),novel=sum(t not in set(a.iloc[fit].phrase) for t in texts))
            if f!='test':
                info.update(compute_track1_metrics(texts,ref,data_dir=DATA))
                if f.startswith('group'):pooled.setdefault(tag,[]).extend(texts)
                log.add('text_score',track='T1',split=f,model=tag,**info)
            stats.setdefault(tag,{})[f]=info
    for name,r in stats.items():
        r['group']=compute_track1_metrics(pooled[name],refs,data_dir=DATA)
        r['mean']=np.mean([r['fold'+str(i)]['t1_score'] for i in range(5)])
        print(name,*[round(float(v),5) for v in [r['mean'],r['retro']['t1_score'],r['group']['t1_score']]],r['test'],flush=True)
    (OUT/'translation.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':evaluate()
