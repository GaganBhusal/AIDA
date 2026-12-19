"""Matched recognition and word scoring. Perturb only held-out queries, never their gallery."""
from collections import Counter
from types import SimpleNamespace
import argparse
import json
import numpy as np
import torch
from scipy.special import softmax
from pose_raw import LOG, BASE, OUT, DATA, FOLDS, tables, read, save, suite, digest
from pose_train import DEV, ARMS, SEEDS, features, checkpoint, text_parts, rec_parts
from deep_rec import Dense
from deep_density import calibrated
from deep_text import SegmentTranslator, norm
from deep_decode import posterior_length, vote, best_path
from aida_nsl.training.metrics import compute_track1_metrics
from transfer_data import metrics


def views(task,arm,device=DEV):
    mode = 'level' if arm=='old' else arm
    dim = 328 if task=='T1' else 288
    def tensor(x):
        x = x[...,:dim]
        return torch.as_tensor(x[:,0] if task=='T1' else x,device=device)
    with np.load(features(task,mode)) as z:
        result = {'clean':tensor(z['clean']), 'stress':tensor(z['stress'])}
        if arm=='old':
            old = np.load(BASE/f'{task}_motion.npz')
            assert np.array_equal(old['ids'],z['ids'])
            result['aligned'] = result.pop('clean')
            result['clean'] = tensor(np.stack([old['x'],old['motion']],1))
            result['damaged'] = tensor(z['uncorrected'])
    return result


def cases(task,stage):
    if stage=='screen':
        return [(f,943) for f in FOLDS[:2]]
    if stage=='test':
        return [('test',seed) for seed in SEEDS]
    base = [(f,seed) for f in FOLDS+['retro','test'] for seed in SEEDS]
    base += [('strict'+str(i),943) for i in range(5 if task=='T1' else 4)]
    if task=='T2':
        base += [('novel'+str(i),943) for i in range(5)]
    return base


def cache(task,f,arm,seed):
    return OUT/f'{task}_{f}_{arm}_{seed}.npz'


def source(task,f,arm,seed):
    if arm!='old':
        return checkpoint(task,f,arm,seed)
    return BASE/(f'T_{f}_adaptive_{seed}.pt' if task=='T1' else f'R_{f}_restore_{seed}.pt')


@torch.no_grad()
def predict(task,f,arm,seed,inputs,meta):
    path = source(task,f,arm,seed)
    state = torch.load(path,map_location=DEV,weights_only=False)
    old = arm=='old'
    if not old:
        assert (state['arm'],state['split'],state['seed'],state['track'])==(arm,f,seed,task)
    keys = list(inputs)
    if f=='test':
        keys = ['clean','aligned'] if old else ['clean']
    normal = lambda x: ((x-state['mu'])/state['sd']).clamp(-5,5)
    if task=='T1':
        a,b,_,sp,former = meta
        train,bank,val = text_parts(a,b,sp,former,f)
        query = val if f!='test' else np.arange(len(a),len(inputs['clean']))
        assert np.array_equal(state['fit' if old else 'train'],train)
        assert np.array_equal(state['bank'],bank) and np.array_equal(state['val'],val)
        words = np.array(state['words'])
        net = SegmentTranslator(len(words),True).to(DEV)
        net.load_state_dict(state['state' if old else 'model'])
        net.eval()
        est = np.load(path.with_suffix('.npz'))['estimate'] if old else state['estimate']
        out = dict(words=words,estimate=est)
        for key in keys:
            h,c = net.encode(normal(inputs[key][query]))
            ranks = [net.decode(h,c,torch.full((len(h),),k,device=DEV)).topk(12,dim=2) for k in range(2,12)]
            out[key+'_token'] = torch.stack([r.indices for r in ranks],1).cpu().numpy().astype('int32')
            out[key+'_logits'] = torch.stack([r.values for r in ranks],1).cpu().numpy()
        if old:
            prev = np.load(path.with_suffix('.npz'))
            assert np.allclose(out['clean_logits'],prev['logits'],atol=.01)
    else:
        train,bank,val,labels = rec_parts(meta,f)
        assert np.array_equal(state['train'],train) and np.array_equal(state['bank'],bank)
        assert np.array_equal(state['val'],val) and set(bank).isdisjoint(val)
        net = Dense().to(DEV)
        net.load_state_dict(state['model'])
        net.eval()
        # The gallery is identical for every query condition. Concatenate the queries
        # and score them in one call. No query-query similarity enters the penalty.
        q = np.arange(len(bank),len(bank)+len(val)*len(keys))
        both = []
        for stream in range(2):
            arr = torch.cat([inputs['clean'][bank,stream]]+[inputs[k][val,stream] for k in keys])
            both.append(calibrated(net,normal(arr),np.arange(len(bank)),q,labels[bank]))
        raw,adj = np.mean(both,axis=0)
        out = {k:z for k,z in zip(keys,np.split(adj,len(keys)))}
        if old:
            prev = np.load(path.with_suffix('.npz'))['scores']
            original = np.split(raw,len(keys))[keys.index('clean')]
            assert np.array_equal(original.argmax(1),prev.argmax(1)),(f,seed)
    return dict(train=train,bank=bank,val=val,**out)


def infer(task,stage):
    meta = tables() if task=='T1' else suite()
    arms = list(ARMS) if stage=='screen' else ['old',read(task+'_choice.json')['arm']]
    for arm in arms:
        todo = [(f,seed) for f,seed in cases(task,stage) if not cache(task,f,arm,seed).exists() or stage=='test']
        if not todo:
            continue
        inputs = views(task,arm)
        for f,seed in todo:
            path = cache(task,f,arm,seed)
            pred = predict(task,f,arm,seed,inputs,meta)
            if stage=='test':
                with np.load(path) as orig:
                    for k,v in pred.items():
                        if v.dtype.kind=='f':
                            assert np.allclose(v,orig[k],atol=1.e-5),k
                        else:
                            assert np.array_equal(v,orig[k]),k
                LOG.add('reloaded',path=path.name,sha256=digest(path))
            else:
                np.savez(path,**pred)
                LOG.add('predictions',path=path.name,sha256=digest(path),checkpoint=digest(source(task,f,arm,seed)),source=digest(__file__))
            print('verified' if stage=='test' else 'scored',path.name,flush=True)
        del inputs


def text_prediction(a,f,entries,prior):
    f0 = f.replace('strict','group')
    duration = np.load(OUT/f'{f0}_duration.npz')
    files = []
    for arm,seed,key in entries:
        with np.load(cache('T1',f,arm,seed)) as d:
            assert np.array_equal(d['train'],duration['fit']) and np.array_equal(d['val'],duration['val'])
            files.append((d['words'],d[key+'_token'],softmax(d[key+'_logits'],axis=-1),d['estimate']))
    words,tokens,probs,est = zip(*files)
    assert all(np.allclose(x,est[0]) for x in est)
    edges = Counter()
    for phrase in a.iloc[duration['fit']].phrase:
        seq = norm(phrase).split()
        edges.update(zip(['']+seq,seq))
    preds = []
    for i,(mass,expect) in enumerate(zip(duration[prior],est[0])):
        idx = [x[i] for x in tokens]
        prob = [x[i] for x in probs]
        k = posterior_length(mass,idx,prob,words,round(float(expect)))
        dist = vote(words,[x[k-2] for x in idx],[x[k-2] for x in prob],k)
        preds.append(best_path(dist,edges,.55))
    assert len(preds)==len(duration['val']) and all(x.strip() for x in preds)
    return preds


def lock(task):
    a,_,_,sp,_ = tables()
    rec = suite() if task=='T2' else None
    stats = {}
    for arm in ARMS:
        stats[arm] = {}
        for f in FOLDS[:2]:
            row = {}
            for key in ('clean','stress'):
                if task=='T1':
                    pred = text_prediction(a,f,[(arm,943,key)],key)
                    row[key] = compute_track1_metrics(pred,a.iloc[sp[f][1]].phrase.tolist(),data_dir=DATA)['t1_score']
                else:
                    z = np.load(cache(task,f,arm,943))
                    row[key] = metrics(rec,z['val'],z[key])['score']
            stats[arm][f] = row
    means = {m:float(np.mean([v for z in r.values() for v in z.values()])) for m,r in stats.items()}
    selected = max(means,key=means.get)
    name = task+'_choice.json'
    if (OUT/name).exists():
        assert read(name)['arm']==selected
    else:
        assert not any(p.name.startswith(task+'_fold2_') for p in OUT.glob('*.pt'))
        save(name,dict(arm=selected,score=means,folds=stats,protocol=digest(OUT/'PROTOCOL.md')))
        LOG.add('lock',track=task,arm=selected,means=means)
    print(task,means,'selected',selected,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task',choices=['T1','T2'])
    p.add_argument('stage',choices=['screen','confirm','test'])
    args = p.parse_args()
    infer(args.task,args.stage)
    if args.stage=='screen':
        lock(args.task)
