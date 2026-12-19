"""Matched full-system and component comparisons for the hold study."""
import json,numpy as np,pandas as pd
from hold_frames import D,P
from pose_raw import suite,tables,FOLDS,DATA,load_aida_tables
from pose_train import rec_parts
from deep_compare import text_draws,rec_draws,interval
from aida_nsl.training.metrics import compute_track1_metrics
from transfer_data import metrics
read=lambda p:json.loads(p.read_text())
alphas=dict(core=0,r25=.25,half=.5,r75=.75,retrained=1)
def signs(f,stress):
    z=np.load(P/f'{f}_recognition.npz')
    v=np.load(D/f'T2_{f}.npz')
    assert np.array_equal(z['val'],v['val'])
    if stress or f=='test':core=z['core_fusion']
    else:
        fam=np.load(P/f'{f}_families.npz')
        ranks=[np.load(P.parent/'review_1628'/f'{f}_{k}_rank.npz') for k in ['shape','motion']]
        assert all(np.array_equal(x['val'],z['val']) for x in ranks+[fam])
        early=(2*fam['aligned']+sum(x['stress'] for x in ranks))/4
        core=.25*(early+fam['tuple_aligned'])+.5*z['mix']
    ret=z['robust' if stress else 'trained']
    out={k:(1-a)*core+a*ret for k,a in alphas.items()}
    crop=np.mean([v[str(seed)+'_trim'+('stress' if stress else '')] for seed in (943,287)],0)
    out['crop_only']=crop
    out['crop']=.5*(core+crop)
    for key,prefix,base in [('','stress' if stress else 'clean','half'),('crop_','trimstress' if stress else 'trim','crop')]:
        for kind in ('sync','dtw'):
            y=v[prefix+'_'+kind]
            out[key+kind]=.8*out[base]+.2*y
            out[key+kind+'_only']=y
    assert all(np.isfinite(x).all() for x in out.values())
    return out
def textkey(k):
    if k in ['crop','crop_only']:return k
    if k.startswith('crop_'):return 'crop'
    return k if k in alphas else 'half'
def main():
    a,b,_,sp,_=tables();s=suite()
    _,_,_,mapping=load_aida_tables(DATA)
    inv={v:k for k,v in mapping.items()}
    raw=read(P.parent/'review_1628'/'clean.json')['folds']
    prior=read(P/'paired.json')['folds']
    rows={};stats={}
    for view in ['clean','stress']:
        draws={};records={}
        for i,f in enumerate(FOLDS+['retro']):
            tx=read(D/f'{f}_words.json')[view]
            rec=signs(f,view=='stress')
            val=s.splits[f][1]
            assert np.array_equal(val,np.load(D/f'T2_{f}.npz')['val'])
            refs=a.iloc[sp[f][1]].phrase.tolist()
            rng=np.random.default_rng(1912+i)
            w1=rng.multinomial(len(refs),np.ones(len(refs))/len(refs),size=2000)
            w2=rng.multinomial(len(val),np.ones(len(val))/len(val),size=2000)
            text={k:compute_track1_metrics(p,refs,data_dir=DATA)['t1_score'] for k,p in tx.items()}
            bt={k:text_draws(p,refs,w1) for k,p in tx.items()}
            records[f]={};draws[f]={}
            for k,z in rec.items():
                t=text[textkey(k)]
                r=metrics(s,val,z)['score']
                records[f][k]=[t,r,(t+r)/2]
                if k.endswith('_only'):continue
                sign=np.concatenate([rec_draws(z.argmax(1),s.labels[val],w) for w in np.array_split(w2,8)])
                draws[f][k]=.5*(bt[textkey(k)]+sign)
            for k,name in [('core','density_fused'),('retrained','trained_stress')]:
                check=raw[f][k] if view=='clean' else prior[f][name]
                assert np.isclose(check['final'],records[f][k][2])
            print(view,f,flush=True)
        rows[view]=records
        stats[view]={}
        for group,fs in [('five',FOLDS),('later',FOLDS[2:]),('replay',['retro'])]:
            avg={k:np.mean([records[f][k] for f in fs],0).tolist() for k in rec}
            ci={h+'-'+k:interval(np.mean([draws[f][h]-draws[f][k] for f in fs],0)) for h,k in [('half','core'),('half','retrained'),('crop','half'),('dtw','sync'),('dtw','half'),('crop_dtw','half'),('crop_sync','core'),('crop_sync','retrained'),('crop_dtw','crop_sync'),('r25','retrained'),('r25','core'),('r75','core')]}
            stats[view][group]=dict(mean=avg,ci=ci)
            print(view,group,{k:round(z[2],5) for k,z in avg.items()})
    (D/'scores.json').write_text(json.dumps(dict(folds=rows,summary=stats),indent=2))
    hard={}
    for view in ['clean','stress']:
        hard[view]={}
        for k in list(alphas)+['crop','crop_sync','crop_dtw','crop_dtw_only','crop_sync_only']:
            refs=[];hyps=[]
            for i in range(5):
                refs.extend(a.iloc[sp['group'+str(i)][1]].phrase.tolist())
                hyps.extend(read(D/f'strict{i}_words.json')[view][textkey(k)])
            detail={'translation':compute_track1_metrics(hyps,refs,data_dir=DATA)['t1_score']}
            for kind,n in [('strict',4),('novel',5)]:
                correct=0
                for i in range(n):
                    f=kind+str(i)
                    z=np.load(P/f'{f}_recognition.npz')
                    _,bank,val,y=rec_parts(s,f)
                    assert np.array_equal(val,z['val']) and not set(bank)&set(val)
                    u,v=('mix','trained') if view=='clean' else ('mixed_stress','robust')
                    if k in alphas:
                        alpha=alphas[k];score=(1-alpha)*z[u]+alpha*z[v]
                    else:
                        extra=np.load(D/f'T2_{f}.npz')
                        assert np.array_equal(extra['val'],val)
                        pref='trimstress' if view=='stress' else 'trim'
                        score=.5*(z[u]+extra['943_'+pref])
                        if k!='crop':
                            timing=extra[pref+'_'+k.split('_')[1]]
                            score=timing if k.endswith('only') else .8*score+.2*timing
                    correct+=int((score.argmax(1)==y[val]).sum())
                detail[kind]=correct
            hard[view][k]=detail
    (D/'exclusions.json').write_text(json.dumps(hard,indent=2))
    print(hard)
    sample=pd.read_csv(DATA/'sample_submission.csv',dtype=str,keep_default_na=False)
    tx=read(D/'test_words.json')['clean']
    answers=signs('test',False)
    checked={}
    for name,z in answers.items():
        df=sample.copy();mask=df.task_type=='translation'
        df.loc[mask,'prediction']=tx[textkey(name)]
        df.loc[~mask,'prediction']=[inv[j] for j in z.argmax(1)]
        assert len(df)==174 and mask.sum()==50 and df.prediction.str.strip().ne('').all() and df.sequence_id.is_unique
        s.metric._align(sample,df,'sequence_id')
        if name in ('core','retrained'):
            assert df.equals(pd.read_csv(P/f'submission_pose_{name}.csv',dtype=str,keep_default_na=False))
        checked[name]=df
    for name in ['half','r25','r75','crop','dtw','crop_dtw','crop_sync','crop_dtw_only']:
        df=checked[name]
        dest=D/f'submission_{name}.csv'
        df.to_csv(dest,index=False)
        assert pd.read_csv(dest,dtype=str,keep_default_na=False).equals(df)
        print(name,{p:df.prediction.ne(checked[p].prediction).groupby(df.task_type).sum().to_dict() for p in ['core','retrained']})
if __name__=='__main__':main()
