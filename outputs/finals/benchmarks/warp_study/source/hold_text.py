"""Blend at word probability level before decoding, with the existing duration prior."""
from collections import Counter
import numpy as np,json
from scipy.special import softmax
from hold_frames import P,D
from pose_raw import tables,FOLDS
from deep_decode import norm,posterior_length,vote,best_path
def decode(f,a,stress):
    prior=np.load(P/(f.replace('strict','group')+'_duration.npz'))
    seeds=[943] if f.startswith('strict') else [943,287]
    files=[]
    for model in ['old','level']:
        for seed in seeds:
            with np.load(P/f'T1_{f}_{model}_{seed}.npz') as u:
                assert np.array_equal(u['val'],prior['val']) and np.array_equal(u['train'],prior['fit'])
                key='stress' if stress else ('aligned' if model=='old' else 'clean')
                files.append((u['words'],u[key+'_token'],softmax(u[key+'_logits'],axis=-1),u['estimate']))
    if (D/f'T1_{f}.npz').exists():
        with np.load(D/f'T1_{f}.npz') as w:
            assert np.array_equal(w['val'],prior['val'])
            for j,seed in enumerate(seeds):
                key=str(seed)+'_trim'+('stress' if stress else '')
                files.append((files[j+len(seeds)][0],w[key+'_token'],softmax(w[key+'_logits'],axis=-1),files[j+len(seeds)][3]))
    edges=Counter()
    for phrase in a.iloc[prior['fit']].phrase:
        seq=norm(phrase).split();edges.update(zip(['']+seq,seq))
    results={}
    for name,alpha,trim in [('core',0,False),('r25',.25,False),('half',.5,False),('r75',.75,False),('retrained',1,False),('crop',.5,True),('crop_only',1,True)]:
        n=len(seeds)
        if trim and len(files)==2*n:continue
        entries=files[:n]+(files[-n:] if trim else files[n:2*n])
        words,ids,prob,est=zip(*entries)
        weights=[1-alpha]*n+[1+alpha]*n
        if alpha==1:
            words,ids,prob=words[n:],ids[n:],prob[n:];weights=[1]*n
        preds=[]
        for i,mass in enumerate(prior['stress' if stress else 'clean']):
            ix=[x[i] for x in ids];pr=[p[i]*v for p,v in zip(prob,weights)]
            k=posterior_length(mass,ix,pr,words,round(float(est[0][i])))
            preds.append(best_path(vote(words,[x[k-2] for x in ix],[x[k-2] for x in pr],k),edges,.55))
        results[name]=preds
    check=json.loads((P/f'{f}_translations.json').read_text())
    assert results['core']==check['mixed_stress' if stress else 'mix']
    assert results['retrained']==check['robust' if stress else 'trained']
    return results
if __name__=='__main__':
    a=tables()[0]
    for f in FOLDS+['retro','test']+['strict'+str(i) for i in range(5)]:
        if not f.startswith('strict') and (D/f'{f}_words.json').exists():continue
        out={view:decode(f,a,view=='stress') for view in (['clean'] if f=='test' else ['clean','stress'])}
        (D/f'{f}_words.json').write_text(json.dumps(out,ensure_ascii=False))
        print(f)
