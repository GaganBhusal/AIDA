"""Learn a distance between independent sign recordings using local hand articulation and trajectories."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from finals_motion_match import DATA, FINALS, bilstm, load_aida_tables, make_cv_splits, compute_track2_metrics
from aida_nsl.data.preprocessing import load_aida_npz, filter_to_80, normalize_body_frame, interpolate_nans
from aida_nsl.data.augmentations import resample_sequence

DEST = FINALS / 'alignment'
STEPS = 20


def extract(path, *, temporal=False, steps=STEPS):
    raw = filter_to_80(load_aida_npz(DATA / path))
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
    if temporal:
        return points, streams
    if steps != STEPS:
        raise ValueError("Custom frame counts require temporal=True")
    descriptors = []
    for stream in streams:
        stream = np.clip(stream, -4., 4.)
        descriptors.extend([stream.mean(0), stream.reshape(5, 4, -1).mean(1).ravel(),
                            np.concatenate([stream.std(0), np.abs(np.diff(stream,axis=0)).mean(0)])])
    descriptors.extend([np.array([np.log(end-start)]), np.array([np.log(len(raw))]), seen.mean(axis=0)])
    return np.concatenate(descriptors).astype('float32'), np.array([len(v) for v in descriptors])


def prepare():
    DEST.mkdir(exist_ok=True)
    _, train, test, mapping = load_aida_tables(DATA)
    _, old, semi, old_mapping = load_aida_tables('aida-2026-nsl-semifinal')
    assert old_mapping == mapping
    all_rows = pd.concat([train, test[test.task_type == 'recognition']], ignore_index=True)
    assert all_rows.sequence_id.is_unique
    data = []
    for i, path in enumerate(all_rows.path):
        desc, dims = extract(path)
        data.append(desc)
        if i % 400 == 0:
            print('Prepared',i,flush=True)
    features = np.stack(data)
    assert np.isfinite(features).all()
    np.savez(DEST / 'features.npz', ids=all_rows.sequence_id.astype(str).to_numpy(dtype=str),
             features=features, dims=dims)
    splits = make_cv_splits(train, n_folds=5, strategy='multishot_cv', seed=42)
    tasks = []
    for fold, root in enumerate([FINALS, FINALS/'overnight']):
        fit, valid = splits[fold]
        tasks.append((f'fold{fold}', fit, valid, root / f'bilstm/track2/fold{fold}_best.pt'))
    tasks.append(('retro', np.flatnonzero(train.sequence_id.isin(old.sequence_id)),
                  np.flatnonzero(train.sequence_id.isin(semi.sequence_id)),
                  Path('outputs/bilstm_track2/track2_full/seed42_final.pt')))
    tasks.append(('test',np.arange(len(train)),np.arange(len(train),len(all_rows)),
                  FINALS/'bilstm/track2_full/seed42_final.pt'))
    for name, fit, valid, ckpt in tasks:
        assert not set(fit).intersection(valid)
        probs = bilstm(ckpt, all_rows.iloc[valid], len(mapping))
        np.savez(DEST / f'{name}.npz', fit=fit, valid=valid, probs=probs)
        print('Saved',name,flush=True)


if __name__ == '__main__':
    prepare()
