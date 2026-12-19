"""Evaluate predeclared recipes on the original clips. Run with POSE_RUN=warp_study."""
from collections import Counter
import sys,json,time
import numpy as np
import pandas as pd
from scipy.special import softmax
from hold_frames import D,P
from hold_compare import signs
from pose_raw import OUT,LOG,DATA,load_aida_tables,FOLDS,suite,tables,digest
from pose_train import checkpoint,rec_parts,STEPS
from pose_eval import cases
from deep_decode import norm,vote,posterior_length,best_path
from deep_compare import text_draws,rec_draws,interval
from aida_nsl.training.metrics import compute_track1_metrics
from transfer_data import metrics

ARMS=['baseline','trim','warp']
RECIPES=['sync','dtw','hybrid','solo']
MODES=['clean','stress']
read=lambda path:json.loads(path.read_text())
def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2))
    LOG.add('results',path=path.name,sha256=digest(path))
def seeds(f):
    return [943] if f.startswith(('strict','novel')) else [943,287]
def cache(task,f,arm,seed):
    return checkpoint(task,f,arm,seed).with_suffix('.npz')

def translate(a,f,mode):
    prior=np.load(P/(f.replace('strict','group')+'_duration.npz'))
    edges=Counter()
    for phrase in a.iloc[prior['fit']].phrase:
        words=norm(phrase).split()
        edges.update(zip(['']+words,words))
    def load(path,key):
        with np.load(path) as u:
            assert np.array_equal(u['val'],prior['val']) and np.array_equal(u['train'],prior['fit'])
            return u['words'],u[key+'_token'],softmax(u[key+'_logits'],axis=-1),u['estimate']
    old=[load(P/f'T1_{f}_old_{seed}.npz','aligned' if mode=='clean' else 'stress') for seed in seeds(f)]
    saved=read(D/f'{f}_words.json')[mode]
    results={}
    for arm in ARMS:
        if arm=='baseline':
            added=[]
            with np.load(D/f'T1_{f}.npz') as data:
                for seed in seeds(f):
                    key=str(seed)+'_trim'+('stress' if mode=='stress' else '')
                    with np.load(P/f'T1_{f}_level_{seed}.npz') as prev:
                        added.append((prev['words'],data[key+'_token'],softmax(data[key+'_logits'],axis=-1),prev['estimate']))
        else:
            added=[load(cache('T1',f,arm,seed),mode) for seed in seeds(f)]
        for solo in (False,True):
            vocab,ids,p,est=zip(*(added if solo else old+added))
            assert all(np.allclose(z,est[0]) for z in est)
            weights=[1]*len(added) if solo else [.5]*len(old)+[1.5]*len(added)
            preds=[]
            for j,mass in enumerate(prior[mode]):
                ii=[z[j] for z in ids]
                pr=[z[j]*weight for z,weight in zip(p,weights)]
                k=posterior_length(mass,ii,pr,vocab,round(float(est[0][j])))
                preds.append(best_path(vote(vocab,[z[k-2] for z in ii],[z[k-2] for z in pr],k),edges,.55))
            if arm=='baseline':assert preds==saved['crop_only' if solo else 'crop']
            results[arm+('_solo' if solo else '')]=preds
    return results

def recognize(s,f,mode):
    train,bank,val,labels=rec_parts(s,f)
    stress=mode=='stress'
    z=np.load(P/f'{f}_recognition.npz')
    assert np.array_equal(val,z['val'])
    hard=f.startswith(('strict','novel'))
    core=z['mixed_stress' if stress else 'mix'] if hard else signs(f,stress)['core']
    result={}
    for arm in ARMS:
        if arm=='baseline':
            u=np.load(D/f'T2_{f}.npz')
            assert np.array_equal(val,u['val'])
            key='trimstress' if stress else 'trim'
            net=np.mean([u[f'{seed}_{key}'] for seed in seeds(f)],0)
            sync,dtw=u[key+'_sync'],u[key+'_dtw']
        else:
            parts=[]
            for seed in seeds(f):
                with np.load(cache('T2',f,arm,seed)) as u:
                    for key,v in [('train',train),('bank',bank),('val',val)]:assert np.array_equal(u[key],v)
                    parts.append([u[mode],u[mode+'_sync'],u[mode+'_dtw']])
            net,sync,dtw=np.mean(parts,0)
        blend=.5*(core+net)
        result[arm+'_sync']=.8*blend+.2*sync
        result[arm+'_hybrid']=.8*blend+.2*dtw
        result[arm+'_dtw']=dtw
        result[arm+'_solo']=net
    # Test identifiers are beyond the labeled training range.
    return result,None if f=='test' else labels[val]
def textname(k):
    return k if k.endswith('_solo') else k.split('_')[0]
def ready(t,f):
    return all(cache(t,f,arm,seed).exists() for arm in ARMS[1:] for seed in seeds(f))
def collect(f,a,s):
    for task in ('T1','T2'):
        if task=='T1' and f.startswith('novel') or task=='T2' and f=='strict4':continue
        p=OUT/(f+'_words.json' if task=='T1' else f+'_signs.npz')
        if p.exists() or not ready(task,f):continue
        modes=['clean'] if f=='test' else MODES
        if task=='T1':
            save(p,{m:translate(a,f,m) for m in modes})
        else:
            data={}
            for m in modes:
                scores,labels=recognize(s,f,m)
                data.update({m+'_'+k:z.argmax(1) for k,z in scores.items()})
            if labels is not None:
                data['labels']=labels
            np.savez(p,**data)
            LOG.add('classes',path=p.name,sha256=digest(p))
        print('collected',p.name,flush=True)

def stats(f,a,b,sp,s,mapping):
    path=OUT/f'{f}_metrics.json'
    if path.exists() or not all((OUT/(f+ext)).exists() for ext in ['_words.json','_signs.npz']):return
    tx=read(OUT/f'{f}_words.json')
    rec=np.load(OUT/f'{f}_signs.npz')
    inv={v:k for k,v in mapping.items()}
    t=a.iloc[sp[f][1]]
    r=b.iloc[s.splits[f][1]]
    refs=t.phrase.tolist()
    assert np.array_equal(r.label_id.to_numpy(),rec['labels'])
    sol=pd.DataFrame(dict(sequence_id=t.sequence_id.tolist()+r.sequence_id.tolist(),
        task_type=['translation']*len(t)+['recognition']*len(r),prediction=refs+r.sign.tolist()))
    old=read(D/'scores.json')['folds']
    rng=np.random.default_rng(1912+(FOLDS+['retro']).index(f))
    w=rng.multinomial(len(t),np.ones(len(t))/len(t),size=2000)
    v=rng.multinomial(len(r),np.ones(len(r))/len(r),size=2000)
    outputs={};draws={}
    for m in MODES:
        bt={k:text_draws(pred,refs,w) for k,pred in tx[m].items()}
        outputs[m]={}
        for arm in ARMS:
            for recipe,prev in zip(RECIPES,['crop_sync','crop_dtw_only','crop_dtw','crop_only']):
                k=arm+'_'+recipe
                pred=rec[m+'_'+k]
                sub=sol.copy()
                sub['prediction']=tx[m][textname(k)]+[inv[j] for j in pred]
                scores=s.metric.compute_components(sol,sub)
                triple=[scores[j] for j in ('t1','t2','final')]
                if arm=='baseline':assert np.allclose(triple,old[m][f][prev]),(f,m,k)
                outputs[m][k]=triple
                br=np.concatenate([rec_draws(pred,rec['labels'],chunk) for chunk in np.array_split(v,8)])
                draws[m+'_'+k]=.5*(bt[textname(k)]+br)
    np.savez(OUT/f'{f}_draws.npz',**draws)
    save(path,outputs)
    print('verified',f,flush=True)

def main():
    assert OUT.name=='warp_study'
    a,b,_,sp,_=tables();s=suite();mapping=load_aida_tables(DATA)[3]
    fs=FOLDS+['retro','test']+['strict'+str(i) for i in range(5)]+['novel'+str(i) for i in range(5)]
    while True:
        for f in fs:
            collect(f,a,s)
            if f in FOLDS+['retro']:stats(f,a,b,sp,s,mapping)
        if '--follow' not in sys.argv or all((OUT/(f+'_signs.npz')).exists() for f in fs if f!='strict4') and (OUT/'strict4_words.json').exists():break
        time.sleep(10)
if __name__=='__main__':main()
