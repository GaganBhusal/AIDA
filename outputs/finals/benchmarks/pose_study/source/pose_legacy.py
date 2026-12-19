"""Re-evaluate three earlier recognition architectures on the same corrected query frames."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from pose_raw import OUT, BASE, LOG, FOLDS, suite, digest
from pose_views import simulate, level, normalize_body_frame, interpolate_nans
from aida_nsl.data.augmentations import resample_sequence
from deep_data import OLD, PREV
from deep_rec import DEV
from transfer_match import TupleNet, match
from sign_recognize import MetricNet
from finals_encoder_sweep import Encoder
from sign_lab import PRIOR
from score_finals_alignment import relative
from transfer_data import metrics

# Frozen descriptor order from finals_alignment.extract for the earlier weights.
def streams20(raw,steps=20):
    raw = raw[:,:80]
    seen = np.isfinite(raw[:, [0,21], 0])
    frames = np.flatnonzero(seen.any(axis=1))
    start, end = (frames[0], frames[-1] + 1) if len(frames) > 3 else (0, len(raw))
    pts, present = interpolate_nans(raw[start:end])
    points = normalize_body_frame(pts, present)
    points = gaussian_filter1d(points, 1.1, axis=0)
    points = resample_sequence(points, steps)
    body = points[:, 72:80, :2]
    # Compare wrist position in a body-centered and a face-centered coordinate system.
    face = points[:, 62, :2]
    streams = [body[:, 2:6].reshape(steps, -1), body[:, 2:6, 1]]
    for i, wrist in enumerate((21, 0)):
        hand = points[:, wrist:wrist+21]
        pos = hand[:, 0, :2]
        pose_wrist = body[:, 5-i]
        rel = hand - hand[:, :1]
        palm = np.median(np.linalg.norm(rel[:, 9], axis=-1))
        rel /= max(0.05, palm)
        rel[:, :, 2] *= 0.6
        fingers = rel[:, 1:].reshape(steps, 5, 4, 3)
        bones = np.diff(fingers, axis=2)
        bones /= np.maximum(0.035, np.linalg.norm(bones, axis=-1, keepdims=True))
        tips = fingers[:, :, -1]
        spread = tips[:, :, None] - tips[:, None]
        a, b = np.triu_indices(5, 1)
        shape = np.concatenate([np.linalg.norm(spread[:, a, b], axis=-1),
                                np.linalg.norm(tips, axis=-1),
                                np.linalg.norm(tips-fingers[:, :, 0], axis=-1)], axis=1)
        bend = (bones[:, :, 1:] * bones[:, :, :-1]).sum(axis=-1)
        streams.extend([pos, pos-pos.mean(0), pos-face, pose_wrist-face,
                        fingers.reshape(steps,-1), bones.reshape(steps,-1), shape,
                        bend.reshape(steps,-1), tips.reshape(steps,-1), fingers[:,:,0].reshape(steps,-1)])
    streams.append(points[:, 21, :2] - points[:, 0, :2])
    streams.append(np.linalg.norm(points[:, 21, :2] - points[:, 0, :2], axis=-1, keepdims=True))
    return np.concatenate(streams,axis=1).clip(-4,4).astype('f')


def prepare(s):
    path = OUT/'legacy_features.npz'
    if not path.exists():
        raw = np.load(OUT/'T2_raw.npz')
        x,idx = raw['x'],raw['offsets']
        base = np.load(OLD/'T2_inputs.npz')
        assert np.array_equal(base['ids'],raw['ids'])
        original = base['x'][:,:,:361]
        q = np.unique(np.concatenate([v for _,v in s.splits.values()]))
        variants = {name:np.empty((len(q),20,361),dtype='f') for name in ['clean','aligned','damaged','stress']}
        for k,i in enumerate(q):
            p = x[idx[i]:idx[i+1]]
            noisy = simulate(p,430000+int(i)) if i<len(s.train) else p
            variants['clean'][k] = streams20(p)
            variants['aligned'][k] = streams20(level(p))
            variants['damaged'][k] = streams20(noisy)
            variants['stress'][k] = streams20(level(noisy))
        assert np.allclose(original[q],variants['clean'],atol=1.e-5)
        np.savez(path,q=q,**variants)
        LOG.add('legacy_features',sha256=digest(path))
    return np.load(path)


@torch.no_grad()
def run():
    s = suite()
    d = prepare(s)
    x = torch.tensor(np.load(OLD/'T2_inputs.npz')['x'][:,:,:361],device=DEV)
    for f,(train,val) in s.splits.items():
        ix = np.searchsorted(d['q'],val)
        assert np.array_equal(d['q'][ix],val)
        keys = ['clean','aligned'] if f=='test' else ['clean','aligned','damaged','stress']
        test = torch.tensor(np.concatenate([d[k][ix] for k in keys]),device=DEV)
        parts = []
        for tag in ('tcn','regional','tuple42','tuple137','tuple2026'):
            if tag=='tcn':
                path = PRIOR/f'{f}_DilatedTCN_all_s2026.pt'
                net = Encoder('DilatedTCN',361).to(DEV)
            elif tag=='regional':
                path = OLD/f'recognizers/{f}_regional_42.pt'
                net = MetricNet('regional',len(s.mapping)).to(DEV)
            else:
                path = PREV/f'{f}_tuples_{tag[5:]}.pt'
                net = TupleNet('tuples').to(DEV)
            ck = torch.load(path,map_location=DEV,weights_only=False)
            assert np.array_equal(ck['valid'],val) and set(ck.get('bank',ck.get('fit')))==set(train)
            net.load_state_dict(ck['model'])
            net.eval()
            norm = lambda a: ((a-ck['mean'])/ck['sd']).clamp(-5,5)
            if tag.startswith('tuple'):
                g,h = net(norm(x[train]))
                q,r = net(norm(test))
                def pool(z):
                    out = np.full((len(s.mapping),len(test)),-np.inf,dtype='f')
                    np.maximum.at(out,s.labels[train],z.cpu().numpy().T)
                    return relative(out.T)
                score = .55*pool(q@g.T)+.45*pool(torch.cat([match(v,h) for v in r.split(16)]))
            else:
                score = relative((net(norm(test))@ck['centers'].T).cpu().numpy())
            old = np.load(path.with_suffix('.npz'))['scores']
            assert np.array_equal(score[:len(val)].argmax(1),old.argmax(1)),(f,tag)
            parts.append(score)
        # Same contribution from the two earlier projection networks and the tuple family.
        z = .5*(np.mean(parts[:2],0)+np.mean(parts[2:],0))
        predictions = dict(zip(keys,np.split(z,len(keys))))
        families = {k:v for k,v in zip(keys,np.split(np.mean(parts[:2],0),len(keys)))}
        families.update({'tuple_'+k:v for k,v in zip(keys,np.split(np.mean(parts[2:],0),len(keys)))})
        split_path = OUT/f'{f}_families.npz'
        np.savez(split_path,train=train,val=val,**families)
        LOG.add('legacy_families',split=f,sha256=digest(split_path))
        dest = OUT/f'{f}_legacy.npz'
        if dest.exists():
            with np.load(dest) as previous:
                for k,z in predictions.items():
                    assert np.allclose(previous[k],z,atol=1.e-5)
            continue
        np.savez(dest,train=train,val=val,**predictions)
        LOG.add('legacy',split=f,sha256=digest(dest),source=digest(__file__))
        if f!='test':
            print(f,{k:round(metrics(s,val,v)['score'],5) for k,v in predictions.items()},flush=True)


if __name__=='__main__':
    run()
