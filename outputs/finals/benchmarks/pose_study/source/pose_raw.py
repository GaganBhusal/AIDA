"""Build a compact ragged cache and audit tracking, geometry and visibility."""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from deep_data import DATA, ROOT, OUT as BASE, FOLDS, GROUPS, load_aida_tables, tables, digest, Ledger
from aida_nsl.data.landmarks_spec import SELECTED_80_INDICES
from aida_nsl.data.preprocessing import filter_to_80, load_aida_npz
from finals_benchmark import Benchmark

OUT = ROOT / os.environ.get('POSE_RUN', 'pose_study')
LOG = Ledger(OUT)


def suite():
    s = Benchmark(LOG)
    s.splits['test'] = np.arange(len(s.train)), np.arange(len(s.train),len(s.train)+124)
    return s


def read(name):
    return json.loads((OUT/name).read_text())


def save(name, data):
    p = OUT/name
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    LOG.add('report', path=name, sha256=digest(p))


def raw_clip(path):
    # Keep pose tracking confidence and a pair of extra anchors at forehead and chin.
    with np.load(DATA/path) as d:
        blocks = []
        for key in ('face','left_hand','pose','right_hand'):
            part = d[key].astype('f')
            part[(part[:,:,:3]==0).all((1,2))] = np.nan
            if key=='pose':
                conf = part[:,[11,12,13,14,15,16],3]
            blocks.append(part[:,:,:3])
        x = np.concatenate(blocks,axis=1)[:,np.r_[SELECTED_80_INDICES,10,152,234,454]]
    return x,conf


def audit(x,conf):
    present = np.isfinite(x[:,[21,0],0])
    ids = np.flatnonzero(present.any(1))
    if len(ids)>3:
        s = slice(ids[0],ids[-1]+1)
        x,conf,present = x[s],conf[s],present[s]
    sh = x[:,72:74,:2]
    span = np.nanmedian(np.linalg.norm(sh[:,0]-sh[:,1],axis=1))
    center = sh.mean(1)
    eye = x[:,64:66,:2].mean(1)
    ratio = np.nanmedian((center[:,1]-eye[:,1])/max(span,.01))
    fwidth = np.nanmedian(abs(x[:,82,0]-x[:,83,0]))
    height = np.nanmedian(abs(x[:,80,1]-x[:,81,1]))
    norm = lambda y: np.linalg.norm(y,axis=-1)/max(.01,span)
    wrists = x[:,[21,0],:2]
    pose = x[:,[77,76],:2]
    err = norm(wrists-pose)
    err_rev = norm(wrists-pose[:,::-1])
    jumps = norm(np.diff(wrists,axis=0))
    return dict(frames=len(x),span=float(span),face_ratio=float(height/max(.01,fwidth)),eye_ratio=float(ratio),
                absent=int((~present.any(0)).any()),right_missing=int(not present[:,0].any()),
                gaps=float((~present.any(1)).mean()),bad_frames=int((err>.35).sum()),
                tracked=int(present.sum()),switches=int(((err>.25)&(err_rev+.12<err)).sum()),
                jumps=int((jumps>.35).sum()),low_pose=int((conf[:,4:]<.5).sum()),
                shoulder_angle=float(np.rad2deg(np.arctan2(np.nanmedian(sh[:,0,1]-sh[:,1,1]),
                                                        abs(np.nanmedian(sh[:,0,0]-sh[:,1,0]))))))


def run():
    a,b,test,_ = load_aida_tables(DATA)
    report = {}
    for task,train,name in [('T1',a,'translation'),('T2',b,'recognition')]:
        frame = pd.concat([train,test[test.task_type==name]],ignore_index=True)
        ref = np.load(BASE/f'{task}_motion.npz')
        ids = frame.sequence_id.to_numpy(dtype=str)
        assert np.array_equal(ids,ref['ids'])
        path = OUT/f'{task}_raw.npz'
        rows = []
        if not path.exists():
            xs,cs,offsets = [],[],[0]
            for k,p in enumerate(frame.path):
                x,c = raw_clip(p)
                if k%250==0:
                    assert np.allclose(x[:,:80],filter_to_80(load_aida_npz(DATA/p)),equal_nan=True)
                    print(task,k,flush=True)
                xs.append(x)
                cs.append(c)
                offsets.append(offsets[-1]+len(x))
            np.savez(path,x=np.concatenate(xs),conf=np.concatenate(cs),offsets=offsets,ids=ids)
            LOG.add('raw',track=task,sha256=digest(path),source=digest(__file__))
            del xs,cs
        with np.load(path) as d:
            x,c,idx = d['x'],d['conf'],d['offsets']
            assert np.array_equal(ids,d['ids'])
        for i,j in zip(idx,idx[1:]):
            rows.append(audit(x[i:j],c[i:j]))
        df = pd.DataFrame(rows)
        assert np.array_equal(df.frames,ref['info'][:,0])
        np.savez(OUT/f'{task}_audit.npz',**df.to_dict(orient='list'))
        for part,q in [('train',df.iloc[:len(train)]),('test',df.iloc[len(train):])]:
            detail = {k:np.round(q[k].quantile([.1,.5,.9]).values,4).tolist()
                      for k in ['frames','span','face_ratio','eye_ratio','gaps','shoulder_angle']}
            detail.update({k:int(q[k].sum()) for k in ('absent','right_missing','tracked','bad_frames','switches','jumps','low_pose')})
            detail.update(n=len(q),affected=int((q.bad_frames>0).sum()),wide=int((q.face_ratio>1.75).sum()))
            report[task+'_'+part]=detail
            print(task,part,detail,flush=True)
        del x,c
    save('population.json',report)

if __name__=='__main__':
    run()
