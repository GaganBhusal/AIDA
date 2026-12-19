"""Use the earlier crop rule for the independently randomized training view."""
from hold_frames import P,D,level,simulate,encode,bounds
from pose_raw import OUT,LOG,digest
import numpy as np
if __name__=='__main__':
    assert OUT.name=='warp_study'
    for task in ['T1','T2']:
        p=D/f'{task}_trim.npz'
        with np.load(p) as cache,np.load(P/f'{task}_raw.npz') as z:
            assert np.array_equal(z['ids'],cache['ids'])
            LOG.add('trim',track=task,sha256=digest(p))
            if task=='T1':continue
            x,ix=z['x'],z['offsets']
            aug=np.load(P/'T2_level.npz')['aug']
            for i in range(len(aug)-124):
                y=level(simulate(x[ix[i]:ix[i+1]],530000+i))
                l,r,_,_,u,v=bounds(y)
                if u+v:aug[i]=encode(y[l+u:len(y)-r-v],48,'level')[:2]
            assert np.isfinite(aug).all()
            path=OUT/'aug.npy'
            np.save(path,aug)
            LOG.add('aug',sha256=digest(path))
