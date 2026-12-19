"""How often do visually generic references attract unrelated queries?"""
import json
import numpy as np
import torch
from deep_data import OUT, LOG, FOLDS, data, suite, digest
from deep_rec import DEV, Dense, match, relative
from deep_compare import read, recognition
from transfer_data import metrics


def penalty(sim, labels, k=10):
    # A row-dependent offset for the query would cancel when ranking classes.
    other = labels[:, None] != labels[None, :]
    neighbors = sim.masked_fill(~other, -torch.inf).topk(k).values
    assert torch.isfinite(neighbors).all()
    return .5 * neighbors.mean(1)


@torch.no_grad()
def calibrated(model, x, bank, val, labels):
    g, h, _ = model(x[np.r_[bank, val]])
    n = len(bank)
    y = torch.tensor(labels[bank], device=x.device)
    def scores(a):
        correction = penalty(a[:n], y)
        def pool(z):
            out = np.full((labels.max()+1, len(val)), -np.inf, dtype='f')
            np.maximum.at(out, labels[bank], z.cpu().numpy().T)
            assert np.isfinite(out).all()
            return relative(out.T)
        return np.stack([pool(a[n:]), pool(a[n:] - correction)])
    glob = scores(g @ g[:n].T)
    loc = scores(torch.cat([match(q, h[:n]) for q in h.split(18)]))
    return .55 * glob + .45 * loc


def run():
    s = suite()
    d = data('T2')
    views = [torch.tensor(d[key][:, :, :288], device=DEV) for key in ('x', 'motion')]
    cfg = read('T2_selection.json')
    rows = {}
    for f, (bank, val) in s.splits.items():
        r = recognition(s, f)
        scaled = []
        for seed in cfg['seeds']:
            ck = torch.load(OUT/f"R_{f}_{cfg['model']}_{seed}.pt", map_location=DEV, weights_only=False)
            assert np.array_equal(ck['train'], bank) and np.array_equal(ck['val'], val)
            model = Dense().to(DEV)
            model.load_state_dict(ck['model'])
            model.eval()
            original, corrected = np.mean([calibrated(model, ((x-ck['mu'])/ck['sd']).clamp(-5,5),
                                        bank, val, s.labels) for x in views], axis=0)
            assert np.array_equal(original.argmax(1), r['seed'+str(seed)].argmax(1))
            scaled.append(corrected)
        values = {'scaled': np.mean(scaled, axis=0)}
        for base in ('previous', 'complete'):
            if base in r:
                values[base+'_scaled'] = .5*(values['scaled'] + r[base])
        p = OUT/f'{f}_density.npz'
        np.savez(p, train=bank, val=val, **values)
        if f != 'test':
            rows[f] = {m: metrics(s, val, z) for m,z in values.items()}
            print(f, {m: round(z['score'],5) for m,z in rows[f].items()}, flush=True)
        LOG.add('density', split=f, sha256=digest(p), source=digest(__file__))
    (OUT/'density.json').write_text(json.dumps(rows, indent=2))
    for name in ('scaled', 'previous_scaled'):
        print(name, np.mean([rows[f][name]['score'] for f in FOLDS]))

if __name__ == '__main__':
    run()
