"""Decode a word lattice from visual slots, phrase analogies, and optional bigram evidence."""
from collections import Counter
import argparse,json
import numpy as np
from scipy.special import softmax
from transfer_data import OUT,DATA,log,tables,norm,digest
from transfer_repeat import vote,inspect_text
from aida_nsl.training.metrics import compute_track1_metrics

def best_path(nodes,edges,weight):
    # Viterbi over each slot's candidates. Reward transitions supported by training sentences.
    beam={'':(0.,[])}
    for node in nodes:
        nxt={}
        for w,mass in node.items():
            score,path=max(((s+weight*np.log1p(min(3,edges[prev,w]))-3.*(w==prev),p)
                          for prev,(s,p) in beam.items()),key=lambda v:v[0])
            nxt[w]=(score+np.log(max(mass,.00001)),path+[w])
        beam=nxt
    return ' '.join(max(beam.values(),key=lambda v:v[0])[1])

def decode(files,bank,top):
    assert all(np.array_equal(files[0]['fit'],x['fit']) and np.array_equal(files[0]['val'],x['val']) for x in files)
    words=[d['words'] for d in files]
    ids=[d['token'] for d in files]
    prob=[softmax(d['logits'],axis=-1) for d in files]
    lengths=files[0]['estimate'].round().astype(int)
    edges=Counter()
    for s in bank:
        w=['']+norm(s).split()
        edges.update(zip(w,w[1:]))
    predictions={k:[] for k in ('paired','ordered','analogy','lattice','switch')}
    predictions['paired']=vote(files)
    ranking=top['base']+.45*top['context']
    weights=softmax(ranking*1.25,axis=1)
    for i,k in enumerate(lengths):
        seq=[];fused=[]
        memory=[norm(s).split() for s in bank[top['indices'][i]]]
        for j in range(k):
            dist=Counter()
            for voc,ix,p in zip(words,ids,prob):
                for w,q in zip(voc[ix[i,j]],p[i,j]):dist[w]+=float(q)/len(words)
            seq.append(dist)
            both=dist.copy()
            for phrase,weight in zip(memory,weights[i]):
                loc=int((j+.5)*len(phrase)/k)
                both[phrase[loc]]+=.48*weight*np.exp(-.5*abs(k-len(phrase)))
            fused.append(both)
        predictions['ordered'].append(best_path(seq,edges,.55))
        predictions['analogy'].append(best_path(fused,edges,0.))
        predictions['lattice'].append(best_path(fused,edges,.55))
        trusted=memory[weights[i].argmax()]
        predictions['switch'].append(' '.join(trusted) if weights[i].max()>.62 and abs(len(trusted)-k)<=1 else predictions['lattice'][-1])
    return predictions

def main(preview=False):
    a,b,frame,splits,former=tables()
    stats={};groups={};refs=[]
    for f,(fit,v) in splits.items():
        if preview and f.startswith('group'):continue
        parts=[np.load(OUT/f'{f}_slots_{m}_{seed}.npz') for seed in (42,137) for m in ('text','dictionary','synth')]
        top=np.load(OUT/f'{f}_text_evidence.npz')
        assert np.array_equal(top['fit'],fit) and np.array_equal(top['val'],v)
        bank=a.iloc[fit].phrase.to_numpy()
        pred=decode(parts,bank,top)
        old=json.loads((OUT/f'{f}_translations.json').read_text())
        for k in ['hybrid','prior','spot_context','generate','replace']:pred[k]=old[k]
        if not f.startswith('group'):assert pred['paired']==json.loads((OUT/f'{f}_extended.json').read_text())['paired']
        ref=a.iloc[v].phrase.tolist() if f!='test' else ['']*len(v)
        if f.startswith('group'):refs+=ref
        for name,text in pred.items():
            assert len(text)==len(v) and all(s.strip() for s in text)
            info=inspect_text(text,ref,bank)
            if f!='test':info.update(compute_track1_metrics(text,ref,data_dir=DATA))
            else:info.pop('matched_new_words');info.pop('exact')
            if f.startswith('group'):groups.setdefault(name,[]).extend(text)
            stats.setdefault(name,{})[f]=info
        path=OUT/f'{f}_paths.json'
        path.write_text(json.dumps(pred,ensure_ascii=False))
        log.add('word_paths',split=f,sha256=digest(path))
    for m,r in stats.items():
        if not preview:r['group']=compute_track1_metrics(groups[m],refs,data_dir=DATA)
        r['mean']=np.mean([r['fold'+str(i)]['t1_score'] for i in range(5)])
        print(m,*[round(t,5) for t in (r['mean'],r['retro']['t1_score'],r.get('group',{}).get('t1_score',0))],r['test'],flush=True)
    path=OUT/('preview.json' if preview else 'paths.json')
    path.write_text(json.dumps(stats,indent=2))
    log.add('paths_audit',sha256=digest(path),preview=preview)
if __name__=='__main__':
    import sys
    main('preview' in sys.argv)
