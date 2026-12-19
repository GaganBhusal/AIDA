"""Check reference-density penalties in galleries built without target signers or classes."""
from types import SimpleNamespace
import json
import numpy as np
import torch
from deep_data import data, suite, OUT, LOG, digest
from deep_compare import read, recognition
from deep_density import calibrated
from deep_rec import DEV, Dense, splits
from deep_strict import participant_splits
from transfer_data import metrics


def run():
    s = suite()
    d = data('T2')
    views = [torch.tensor(d[k][:,:,:288], device=DEV) for k in ('x','motion')]
    cfg = read('T2_selection.json')
    out = {'classes': {}, 'signers': {}}

    def assess(f, subset, bank, val, seeds, previous):
        scaled = []
        for seed in seeds:
            path = OUT/f"R_{f}_{cfg['model']}_{seed}.pt"
            ck = torch.load(path, map_location=DEV, weights_only=False)
            assert np.array_equal(ck['bank'],bank) and np.array_equal(ck['val'],val)
            assert set(ck['train']).issubset(bank) and set(bank).isdisjoint(val)
            model = Dense().to(DEV)
            model.load_state_dict(ck['model'])
            model.eval()
            z, adjusted = np.mean([calibrated(model, ((x-ck['mu'])/ck['sd']).clamp(-5,5),
                                           bank, val, subset.labels) for x in views],axis=0)
            assert np.array_equal(z.argmax(1), np.load(path.with_suffix('.npz'))['scores'].argmax(1))
            scaled.append(adjusted)
        avg = np.mean(scaled,axis=0)
        both = .5*(avg+previous)
        file = OUT/f'{f}_stress.npz'
        np.savez(file, bank=bank, val=val, scaled=avg, combined=both)
        LOG.add('stress', split=f, sha256=digest(file), source=digest(__file__))
        return {'scaled':metrics(subset,val,avg), 'combined':metrics(subset,val,both)}

    for f,(train,bank,val) in splits(s).items():
        if not f.startswith('novel'):
            continue
        assert set(s.labels[train]).isdisjoint(s.labels[val])
        out['classes'][f] = assess(f,s,bank,val,cfg['seeds'],recognition(s,f)['previous'])
    for f,train,val,labels in participant_splits(s.train):
        y = np.searchsorted(labels,s.labels)
        y[~np.isin(s.labels,labels)] = -1
        local = SimpleNamespace(labels=y, metric=s.metric)
        ref = np.load(OUT/f'{f}_rec_check.npz')
        assert np.array_equal(ref['train'],train) and np.array_equal(ref['val'],val)
        out['signers'][f] = assess(f,local,train,val,[943],ref['reference'])
    for k, rows in out.items():
        for m in ('scaled','combined'):
            print(k,m,sum(z[m]['correct'] for z in rows.values()),sum(z[m]['n'] for z in rows.values()),
                  np.mean([z[m]['score'] for z in rows.values()]))
    (OUT/'stress.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    run()
