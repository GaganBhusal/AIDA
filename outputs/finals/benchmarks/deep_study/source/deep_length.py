"""Measure duration errors without using held-out text for any deployable prediction."""
from collections import Counter
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from deep_data import OUT,LOG,data,tables,FOLDS,digest

def descriptors(raw):
    # Direction changes, movement peaks and accumulated displacement over a horizontal timeline.
    x=raw['x'];length=raw['info'][:,0:1]
    views=[x[:,:,135:137],x[:,:,279:281],x[:,:,:60],x[:,:,144:204],x[:,:,288:]]
    cues=[np.log1p(length),length/150.,np.log1p(raw['info'][:,1:2])]
    for block in views:
        for scale in (1.,3.):
            diff=np.diff(gaussian_filter1d(block,scale,axis=1),axis=1)
            speed=np.sqrt(np.mean(diff**2,axis=2))
            peaks=[len(find_peaks(row,prominence=.5*row.mean(),distance=4)[0]) for row in speed]
            cues.extend([np.asarray(peaks)[:,None],np.log1p(speed.sum(1,keepdims=True)),
                         (speed.mean(1)/(speed.std(1)+.01))[:,None]])
    return np.concatenate(cues,axis=1)

def run():
    a,b,frame,splits,former=tables()
    raw=data('T1');features=descriptors(raw)
    y=a.phrase.str.split().str.len().to_numpy()
    report={}
    for f,(fit,v) in splits.items():
        val=v if f!='test' else np.arange(len(a),len(features))
        ridge=Ridge(alpha=.5).fit(features[fit,:1],y[fit])
        original=ridge.predict(features[val,:1]).clip(2,11)
        tree=ExtraTreesRegressor(n_estimators=240,min_samples_leaf=3,max_features=.55,random_state=943,n_jobs=1)
        tree.fit(features[fit],y[fit])
        votes=np.stack([e.predict(features[val]) for e in tree.estimators_])
        est=votes.mean(0).clip(2,11)
        # Smoothed probability mass over all plausible output lengths.
        mass=np.exp(-.5*((votes[:,:,None]-np.arange(2,12))/.75)**2).mean(0)
        mass/=mass.sum(1,keepdims=True)
        path=OUT/f'{f}_duration.npz'
        np.savez(path,fit=fit,val=v,original=original,forest=est,prob=mass)
        LOG.add('duration',split=f,sha256=digest(path),n=len(fit))
        if f=='test':continue
        rows={}
        for name,result in [('ridge',original),('forest',est),('mode',2+mass.argmax(1))]:
            rows[name]=dict(mae=np.mean(abs(result-y[v])),exact=np.mean(result.round()==y[v]),
                            within=np.mean(abs(result.round()-y[v])<=1))
        report[f]=rows
        print(f,rows,flush=True)
    dest=OUT/'length.json';dest.write_text(json.dumps(report,indent=2))
    LOG.add('length_audit',sha256=digest(dest))
if __name__=='__main__':run()
