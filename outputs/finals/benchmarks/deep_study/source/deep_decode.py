"""Compare signal, lengths and word paths while keeping diagnostic oracle lengths separate."""
from collections import Counter
import argparse,json
import numpy as np
from scipy.special import softmax
from deep_data import DATA,OUT,PREV,FOLDS,GROUPS,tables,LOG,digest,norm
from transfer_paths import best_path
from transfer_repeat import inspect_text
from aida_nsl.training.metrics import compute_track1_metrics


def vote(words,ix,prob,k):
    result=[Counter() for _ in range(k)]
    for vocab,ids,p in zip(words,ix,prob):
        for j in range(k):
            for word,score in zip(vocab[ids[j]],p[j]):
                result[j][word]+=float(score)/len(words)
    return result


def fuse(a,b):
    assert len(a)==len(b)
    return [Counter({w:.5*(x[w]+y[w]) for w in x.keys()|y.keys()}) for x,y in zip(a,b)]


def posterior_length(mass,ids,prob,vocab,expected):
    # Prefer high agreement across seeds. Use the training-only length model as a prior.
    merit=[]
    for k in range(2,12):
        dist=vote(vocab,[z[k-2] for z in ids],[z[k-2] for z in prob],k)
        confidence=np.mean([np.log(max(d.values())) for d in dist])
        merit.append(confidence+.48*np.log(.02+mass[k-2])-.08*abs(k-expected))
    return 2+int(np.argmax(merit))

def load_predictions(f,fit,val,with_extra):
    record=json.loads((OUT/'T1_selection.json').read_text())
    mode=record['model']
    parts=[]
    for seed in record['seeds']:
        with np.load(OUT/f'T_{f}_{mode}_{seed}.npz') as d:
            assert np.array_equal(d['fit'],fit) and np.array_equal(d['val'],val)
            parts.append({k:d[k] for k in ['words','token','logits','estimate','pred']})
    old=[]
    for seed in (42,137):
        for m in ('text','dictionary','synth'):
            with np.load(PREV/f'{f}_slots_{m}_{seed}.npz') as d:
                assert np.array_equal(d['fit'],fit) and np.array_equal(d['val'],val)
                old.append({k:d[k] for k in ['words','token','logits','estimate']})
    counts=parts[0]['estimate'].round().astype(int)
    assert all(np.array_equal(counts,d['estimate'].round()) for d in parts+old)
    if with_extra:
        with np.load(OUT/f'{f}_duration.npz') as d:
            assert np.array_equal(d['fit'],fit) and np.array_equal(d['val'],val)
            duration={k:d[k] for k in ['original','forest','prob']}
    else:duration=None
    return parts,old,counts,duration


def decode(f,fit,val,a):
    parts,old,counts,duration=load_predictions(f,fit,val,True)
    vocab=[w['words'] for w in parts];ovocab=[w['words'] for w in old]
    edges=Counter()
    for line in a.iloc[fit].phrase:
        words=norm(line).split()
        edges.update(zip(['']+words,words))
    preds={k:[] for k in ['previous','direct','blend','forest','length_search','switch']}
    old_paths=json.loads((PREV/f'{f}_paths.json').read_text())
    preds['previous_switch']=old_paths['switch']
    preds['seed943']=parts[0]['pred'].tolist();preds['seed287']=parts[1]['pred'].tolist()
    actual=a.iloc[val].phrase.str.split().str.len().to_numpy() if f!='test' else None
    oracle=[]
    confidence=[]
    for i,k in enumerate(counts):
        ids=[d['token'][i] for d in parts];probs=[softmax(d['logits'][i],axis=-1) for d in parts]
        def visual(n):
            return vote(vocab,[z[n-2] for z in ids],[z[n-2] for z in probs],n)
        def decode_path(dist):return best_path(dist,edges,.55)
        prev=vote(ovocab,[w['token'][i] for w in old],[softmax(w['logits'][i],axis=-1) for w in old],k)
        assert decode_path(prev)==old_paths['ordered'][i]
        proposal=visual(k)
        mixture=fuse(proposal,prev)
        forest=int(np.rint(duration['forest'][i]))
        length=posterior_length(duration['prob'][i],ids,probs,vocab,k)
        preds['previous'].append(old_paths['ordered'][i])
        preds['direct'].append(decode_path(proposal))
        preds['blend'].append(decode_path(mixture))
        preds['forest'].append(decode_path(visual(forest)))
        preds['length_search'].append(decode_path(visual(length)))
        # Same retrieval confidence cutoff as the previous hybrid system.
        confidence.append(float(np.mean([max(d.values()) for d in mixture])))
        if actual is not None:oracle.append(decode_path(visual(int(actual[i]))))
    ck=np.load(PREV/f'{f}_text_evidence.npz')
    assert np.array_equal(ck['fit'],fit) and np.array_equal(ck['val'],val)
    rank=softmax(1.25*(ck['base']+.45*ck['context']),axis=1)
    bank=a.iloc[fit].phrase.to_numpy()
    retrieved=bank[ck['indices'][np.arange(len(val)),rank.argmax(1)]]
    preds['switch']=[word if conf>.62 and abs(len(word.split())-k)<=1 else text
                     for word,conf,k,text in zip(retrieved,rank.max(1),counts,preds['blend'])]
    if actual is not None:preds['oracle_only']=oracle
    return preds

def run(screen=False):
    a,b,frame,splits,former=tables()
    out={};group={};references=[]
    for f,(fit,val) in splits.items():
        if screen and f not in FOLDS[:2]:continue
        pred=decode(f,fit,val,a)
        if f!='test':
            refs=a.iloc[val].phrase.tolist()
            if f in GROUPS:references+=refs
        else:
            assert 'oracle_only' not in pred
            refs=['']*len(val)
        for name,text in pred.items():
            assert len(text)==len(refs) and all(w.strip() for w in text)
            row=inspect_text(text,refs,a.iloc[fit].phrase.tolist())
            if f=='test':
                for k in ('exact','matched_new_words'):row.pop(k)
            else:
                row.update(compute_track1_metrics(text,refs,data_dir=DATA))
                if f in GROUPS:group.setdefault(name,[]).extend(text)
            out.setdefault(name,{})[f]=row
        dest=OUT/f'{f}_t1.json'
        dest.write_text(json.dumps(pred,ensure_ascii=False))
        LOG.add('decode',split=f,sha256=digest(dest),source=digest(__file__))
    for name,r in out.items():
        r['screen']=np.mean([r[f]['t1_score'] for f in FOLDS[:2]])
        if not screen:
            r['check']=np.mean([r[f]['t1_score'] for f in FOLDS[2:]])
            r['mean']=np.mean([r[f]['t1_score'] for f in FOLDS])
            r['group']=compute_track1_metrics(group[name],references,data_dir=DATA)
            print(name,*[round(t,5) for t in [r['screen'],r['check'],r['mean'],r['retro']['t1_score'],r['group']['t1_score']]])
        else:print(name,round(r['screen'],5))
    name='t1_screen.json' if screen else 't1_results.json'
    (OUT/name).write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    import sys
    run('screen' in sys.argv)
