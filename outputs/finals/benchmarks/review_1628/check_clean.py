"""Replay unchanged verifier recipes on aligned, undistorted held-out clips."""
import os
os.environ['POSE_RUN']='review_1628'
import pose_verifiers as v
from pathlib import Path
import numpy as np
base = v.OUT.parent/'pose_study'
# Query streams now pass through unchanged before the standard alignment.
v.simulate=lambda points,seed:points
if not (v.OUT/'T2_raw.npz').exists():
    (v.OUT/'T2_raw.npz').symlink_to('../pose_study/T2_raw.npz')
v.main()
for f in ['fold0','fold1','fold2','fold3','fold4','retro','test']:
 for k in ['motion','shape','lstm']:
    file=f'{f}_{k}_rank.npz'
    if not (base/file).exists():continue
    a,b=np.load(v.OUT/file),np.load(base/file)
    assert np.array_equal(a['val'],b['val']) and np.array_equal(a['fit'],b['fit'])
    assert np.array_equal(a['clean'].argmax(1),a['damaged'].argmax(1))
    if f=='test':assert np.array_equal(a['stress'].argmax(1),b['stress'].argmax(1))
print('Matched input controls passed.')
