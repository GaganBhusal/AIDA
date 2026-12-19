"""Post-five-fold hypothesis. Keep historical translations, replace only recognition."""
from warp_score import (OUT,D,DATA,suite,read,save,digest,load_aida_tables,FOLDS,MODES,rec_draws,interval)
import pandas as pd
import numpy as np

def run():
    s=suite()
    a,b,test,mapping=load_aida_tables(DATA)
    original=read(OUT/'summary.json')
    out={}
    for m in MODES:
        folds={};deltas={}
        for i,f in enumerate(FOLDS+['retro']):
            scores=original['folds'][f][m]
            t=scores['baseline_sync'][0];r=scores['trim_dtw'][1]
            folds[f]=[t,r,(t+r)/2]
            with np.load(OUT/(f+'_signs.npz')) as z:
                y=z['labels']
                rng=np.random.default_rng(11937+i)
                weights=rng.multinomial(len(y),np.ones(len(y))/len(y),size=2000)
                def boot(k):
                    return np.concatenate([rec_draws(z[m+'_'+k],y,w) for w in np.array_split(weights,8)])
                new=boot('trim_dtw')
                deltas[f]={name:.5*(new-boot(name)) for name in ['baseline_sync','baseline_dtw']}
        report=dict(folds=folds)
        for key,fs in [('five',FOLDS),('later',FOLDS[2:]),('replay',['retro'])]:
            means=np.mean([folds[f] for f in fs],0).tolist()
            report[key]=dict(means=means)
            for k in deltas['fold0']:
                delta=np.mean([deltas[f][k] for f in fs],0)
                report[key][k]=dict(change=means[-1]-original['summary'][m][key]['means'][k][-1],ci=interval(delta))
        ex=original['exclusion'][m]
        report['exclusions']=dict(ex['trim_dtw'],translation=ex['baseline_sync']['translation'])
        out[m]=report
        print(m,report)
    csv=lambda p:pd.read_csv(p,dtype=str,keep_default_na=False)
    template=csv(DATA/'sample_submission.csv')
    df=csv(D/'submission_crop_dtw_only.csv')
    newer=csv(OUT/'submission_trim_dtw.csv')
    assert df.iloc[:,:2].equals(template.iloc[:,:2]) and newer.iloc[:,:2].equals(df.iloc[:,:2])
    mask=df.task_type=='recognition'
    assert mask.sum()==124 and len(df)==174 and df.sequence_id.is_unique
    out['changes']={name:int(df.loc[mask,'prediction'].ne(other.loc[mask,'prediction']).sum()) for name,other in [('dtw',newer)]}
    df.loc[mask,'prediction']=newer.loc[mask,'prediction']
    sync=csv(D/'submission_crop_sync.csv')
    assert df[~mask].equals(sync[~mask]) and df[mask].prediction.isin(mapping).all()
    out['changes']['sync']=int(df.prediction.ne(sync.prediction).sum())
    s.metric._align(template,df,'sequence_id')
    path=OUT/'submission_cross.csv'
    df.to_csv(path,index=False)
    assert df.equals(csv(path))
    out['sha256']=digest(path)
    save(OUT/'cross.json',out)
if __name__=='__main__':run()
