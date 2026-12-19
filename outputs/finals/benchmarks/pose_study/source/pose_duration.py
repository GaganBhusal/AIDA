"""Keep the old ExtraTrees training recipe, recompute query inputs in their actual view."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from pose_raw import OUT, BASE, LOG, digest, tables
from pose_views import simulate, level, encode
from deep_length import descriptors


def run():
    a,b,_,sp,_ = tables()
    ref = np.load(BASE/'T1_motion.npz')
    raw = np.load(OUT/'T1_raw.npz')
    base = descriptors(ref)
    idx = raw['offsets']
    points = raw['x']
    features = {'raw_clean':base}
    with np.load(OUT/'T1_level.npz') as cache:
        assert np.array_equal(cache['ids'],ref['ids'])
        for mode in ('clean','stress','uncorrected'):
            aux = []
            for j,(i,k) in enumerate(zip(idx,idx[1:])):
                x = points[i:k]
                if mode!='clean' and j<len(a):
                    x = simulate(x,430000+j)
                if mode!='uncorrected':
                    x = level(x)
                aux.append(encode(x,96,'level')[2])
            features[mode] = descriptors({'x':cache[mode][:,0], 'info':np.stack(aux)})
    y = a.phrase.str.split().str.len().to_numpy()
    for f,(fit,v) in sp.items():
        q = v if f!='test' else np.arange(len(a),len(base))
        model = ExtraTreesRegressor(n_estimators=240,min_samples_leaf=3,max_features=.55,random_state=943,n_jobs=1)
        model.fit(base[fit],y[fit])
        dist = {}
        for key,x in features.items():
            votes = np.stack([est.predict(x[q]) for est in model.estimators_])
            mass = np.exp(-.5*((votes[:,:,None]-np.arange(2,12))/.75)**2).mean(0)
            dist[key] = mass/mass.sum(1,keepdims=True)
        prior = np.load(BASE/f'{f}_duration.npz')
        assert np.array_equal(prior['fit'],fit) and np.array_equal(prior['val'],v)
        assert np.allclose(dist['raw_clean'],prior['prob'])
        dest = OUT/f'{f}_duration.npz'
        np.savez(dest,fit=fit,val=v,**dist)
        LOG.add('duration',split=f,sha256=digest(dest))
    print('Original length probabilities reproduced on every split',flush=True)


if __name__=='__main__':
    run()
