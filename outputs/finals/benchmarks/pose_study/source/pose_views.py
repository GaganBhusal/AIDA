"""Clip-specific coordinate normalization and simulated camera stress tests."""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation
from pose_raw import OUT, BASE, LOG, digest, save
from aida_nsl.data.preprocessing import interpolate_nans, normalize_body_frame

MODES = ('level','smooth','anchor')


def unit(v):
    return v / max(1e-8, float(np.linalg.norm(v)))


def basis(x):
    # For a visible wrist, the hand and body estimators share x,y but use different
    # depth origins. The line separating their wrist predictions estimates camera z.
    h = x[:,[21,0]].reshape(-1,3)
    p = x[:,[77,76]].reshape(-1,3)
    valid = np.isfinite(h).all(1) & np.isfinite(p).all(1)
    diff = (h-p)[valid]
    diff = diff[np.linalg.norm(diff,axis=1)>.25]
    if len(diff)<4 or np.max(abs(h[valid,2]),initial=0)<1.e-5:
        z = np.array([0.,0.,1.])
    else:
        z = unit(np.median(diff/np.linalg.norm(diff,axis=1,keepdims=True),axis=0))
        if z[2]<0:
            z = -z
        if z[2]<.5:
            z = np.array([0.,0.,1.])
        # Plane fit is ill-conditioned on short, nearly stationary hand tracks.
        points = h[valid]
        _,s,v = np.linalg.svd(points-points.mean(0),full_matrices=False)
        normal = v[-1]*np.sign(v[-1,2])
        if s[1] > 4*s[2] and normal@z>.985:
            z = unit(.55*z+.45*normal)
    def axis(i,j):
        d = np.nanmedian(x[:,i]-x[:,j],axis=0)
        return unit(d-z*(d@z))
    xx = unit(.75*axis(72,73)+.25*axis(65,64))
    if not np.isfinite(xx).all() or abs(xx@z)>.001 or np.linalg.norm(xx)<.9:
        xx = unit(np.cross([0.,1.,0.],z))
    yy = unit(np.cross(z,xx))
    return np.stack([xx,yy,z],1).astype('f')


def simulate(x, seed, jitter=.008):
    rng = np.random.default_rng(seed)
    # The perturbation distribution is fixed across splits. Labels and participants
    # are never used. A different seed range is used for the training augmentation.
    angles = [rng.uniform(-22,22),rng.choice([-1.,1.])*rng.uniform(15,37),rng.uniform(-14,14)]
    mat = Rotation.from_euler('xyz',angles,degrees=True).as_matrix().astype('f')
    shift = np.array([.5,.5,0.],dtype='f')
    y = ((x-shift)@mat.T)*np.float32(rng.uniform(.83,1.20))+shift
    y += rng.uniform(-.08,.08,3).astype('f')
    y += rng.normal(0,jitter,y.shape).astype('f')
    return y


def disagreement(x):
    r = np.linalg.norm(x[:,[21,0],:2]-x[:,[77,76],:2],axis=-1)
    span = max(.02,np.nanmedian(np.linalg.norm(x[:,72,:2]-x[:,73,:2],axis=-1)))
    return int((r>.35*span).sum()),int(np.isfinite(r).sum()),float(np.nanmedian(r)/span)


def level(x):
    return x@basis(x)


def encode(x,n,mode):
    x = x[:,:80]
    vis=np.isfinite(x[:,[21,0],0])
    ids=np.flatnonzero(vis.any(1))
    if len(ids)>3:
        x=x[ids[0]:ids[-1]+1];vis=vis[ids[0]:ids[-1]+1]
    x=normalize_body_frame(*interpolate_nans(x))
    if mode in ('smooth','anchor'):
        # Reject isolated tracking spikes before smoothing a noisy derivative.
        center=median_filter(x,size=(3,1,1),mode='nearest')
        x=np.clip(x,center-.10,center+.10)
        x=gaussian_filter1d(x,1.85,axis=0)
    else:
        x=gaussian_filter1d(x,1.15,axis=0)
    if mode=='anchor':
        face=np.median(np.linalg.norm(x[:,64,:2]-x[:,65,:2],axis=1))
        factor=np.clip(.33/max(.05,face),.65,1.55)
        x[:,:,:2]*=factor
        x[:,:,2]*=factor
    blocks=[];energy=[]
    for j,(start,pose) in enumerate([(21,77),(0,76)]):
        hand=x[:,start:start+21].copy()
        present=vis[:,j]
        local=hand[:,1:]-hand[:,:1]
        size=np.linalg.norm(local[:,8],axis=1)
        scale=max(.04,np.median(size[present])) if present.any() else 1.
        if mode in ('smooth','anchor') and present.any():
            # Average across several palm rays to reduce dependence on one noisy point.
            rays=np.linalg.norm(local[:,[4,8,12,16]],axis=2).mean(1)
            scale=max(.04,np.median(rays[present]))
        local/=scale
        local[:,:,2]*=.65
        fingers=local.reshape(len(x),5,4,3)
        bone=np.diff(fingers,axis=2)
        bone/=np.maximum(.035,np.linalg.norm(bone,axis=-1,keepdims=True))
        tips=fingers[:,:,-1]
        a,b=np.triu_indices(5,1)
        bend=(bone[:,:,1:]*bone[:,:,:-1]).sum(-1)
        shape=np.concatenate([np.linalg.norm(tips[:,a]-tips[:,b],axis=2),
                 np.linalg.norm(tips,axis=2),np.linalg.norm(tips-fingers[:,:,0],axis=2)],1)
        # Interpolated finger shapes fade during gaps. Pose wrist remains as a trajectory fallback.
        reliability=gaussian_filter1d(present.astype('f'),2.0)
        wrist=hand[:,0,:2]*reliability[:,None]+x[:,pose,:2]*(1-reliability[:,None])
        articulation=np.concatenate([local.reshape(len(x),60),bone.reshape(len(x),45),shape,bend.reshape(len(x),10)],1)
        body=np.concatenate([wrist,wrist-x[:,62,:2],x[:,pose,:2],x[:,pose-2,:2],reliability[:,None]],1)
        if mode=='anchor':
            wrist=hand[:,0,:2]-x[:,62,:2]
            mean=wrist[present].mean(0) if present.any() else np.zeros(2)
            rel=wrist-mean
            delta=np.gradient(wrist,axis=0)
            tip=hand[:,8,:2]-x[:,42,:2]
            body=np.column_stack((wrist,rel,delta,tip,reliability))*reliability[:,None]
            wrist=rel*reliability[:,None]
        blocks.extend([articulation*reliability[:,None],body])
        w=np.linalg.norm(np.diff(wrist,axis=0,prepend=wrist[:1]),axis=1)
        s=np.mean(np.abs(np.diff(articulation,axis=0,prepend=articulation[:1])),1)
        energy.append(w+.65*s*reliability)
    lips=x[:,42:62,:2]
    lips=(lips-lips.mean(1,keepdims=True))/np.maximum(.10,np.linalg.norm(x[:,64,:2]-x[:,65,:2],axis=1)[:,None,None])
    blocks.append((lips-lips.mean(0)).reshape(len(x),40))
    z=np.concatenate(blocks,1).clip(-4,4)
    e=gaussian_filter1d(np.maximum(*energy),2.)
    e=np.minimum(e,max(.001,np.quantile(e,.95)))
    phase=np.cumsum(e+.65*e.mean()+.0001);phase-=phase[0];phase/=max(.000001,phase[-1])
    grid=np.linspace(0,1,n)
    def sample(src):
        v=np.interp(grid,src,np.arange(len(z)))
        i=v.astype(int)
        return z[i]+(z[np.minimum(i+1,len(z)-1)]-z[i])*(v-i)[:,None]
    linear=np.linspace(0,1,len(x))
    feat=np.r_[len(x),e.sum(),e.mean(),e.std(),np.quantile(e,[.1,.5,.9]),vis.mean(0),vis.all(1).mean()]
    return sample(linear).astype('f'),sample(phase).astype('f'),feat


def build(task,mode):
    cache = OUT/f'{task}_{mode}.npz'
    if cache.exists():
        return
    with np.load(OUT/f'{task}_raw.npz') as d:
        raw,offsets,ids = d['x'],d['offsets'],d['ids']
    base = np.load(BASE/f'{task}_motion.npz')
    assert np.array_equal(ids,base['ids'])
    n = 96 if task=='T1' else 48
    train = len(ids)-(50 if task=='T1' else 124)
    keys = ['clean','stress','aug']
    if mode=='level':
        keys += ['uncorrected']
    views = {key:np.empty((len(ids),2,n,328),dtype='f') for key in keys}
    quality = []
    reference = base['x']
    for j,(start,end) in enumerate(zip(offsets,offsets[1:])):
        x = raw[start:end]
        corrected = level(x)
        if j%300==0:
            print(task,mode,j,flush=True)
            assert np.allclose(encode(x,n,'level')[0],reference[j],atol=2e-5)
        stress = simulate(x,430000+j) if j<train else x
        matrices = {'clean':corrected,'stress':level(stress) if j<train else corrected,
                    'aug':level(simulate(x,530000+j)) if j<train else corrected}
        if mode=='level':
            matrices['uncorrected']=stress
            quality.append([*disagreement(x),*disagreement(corrected),*disagreement(stress),*disagreement(matrices['stress'])])
        for tag,array in matrices.items():
            if j>=train and tag in ('aug','stress'):
                views[tag][j]=views['clean'][j]
            else:
                views[tag][j]=encode(array,n,mode)[:2]
    if quality:
        q = np.asarray(quality)
        report = {}
        for name,sub in [('train',q[:train]),('test',q[train:])]:
            report[name] = {}
            for i,label in enumerate(('raw','corrected','stress_raw','stress_corrected')):
                bad,total,err = sub[:,i*3:i*3+3].T
                report[name][label]=dict(bad=int(bad.sum()),total=int(total.sum()),
                                         rate=float(bad.sum()/total.sum()),median=float(np.nanmedian(err)))
        save(task+'_geometry.json',report)
        print(report,flush=True)
    assert all(np.isfinite(v).all() for v in views.values())
    np.savez(cache,ids=ids,**views)
    LOG.add('features',track=task,mode=mode,path=cache.name,sha256=digest(cache),source=digest(__file__))


if __name__=='__main__':
    for mode in sys.argv[1:] or MODES:
        for task in ('T1','T2'):
            build(task,mode)
