"""Learn a low-dimensional within-sign distance from pairs of labeled recordings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from finals_motion_match import BASE, DATA, FINALS, OUT, bilstm, describe
from finals_pair_match import views
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.training.metrics import compute_track2_metrics, load_official_metric_module


def distances(bank, query, features):
    bank_views = [np.stack(x) for x in zip(*(features[p] for p in bank.path))]
    query_views = [np.stack(x) for x in zip(*(features[p] for p in query.path))]
    reference = []
    target = []
    for b, q in zip(bank_views,query_views):
        avg = b.mean(axis=0)
        sd = np.maximum(b.std(axis=0),max(0.002,float(b.std(axis=0).mean())*0.5))
        b = np.clip((b-avg)/sd,-5,5)
        q = np.clip((q-avg)/sd,-5,5)
        # De-emphasize signer-specific location/scale using only the bank for calibration.
        for signer in bank.participant_id.unique():
            fit = bank.participant_id.to_numpy()==signer
            val = query.participant_id.to_numpy()==signer
            offset = b[fit].mean(axis=0)*fit.sum()/(fit.sum()+25)
            q[val] -= 0.65*offset
            b[fit] -= 0.65*offset
        reference.append(b/np.sqrt(b.shape[1]))
        target.append(q/np.sqrt(q.shape[1]))
    reference = np.concatenate(reference,axis=1)
    target = np.concatenate(target,axis=1)
    pca = PCA(96,svd_solver="randomized",random_state=42)
    a = pca.fit_transform(reference)
    b = pca.transform(target)
    scale = (pca.explained_variance_+0.015)**0.5
    a /= scale
    b /= scale
    residuals = []
    for idx in bank.groupby("label_id").indices.values():
        if len(idx)>1:
            z=a[idx]
            residuals.extend((z-z.mean(axis=0))*np.sqrt(len(idx)/(len(idx)-1)))
    noise = np.cov(np.stack(residuals).T)
    noise = 0.6*noise + 0.4*np.diag(np.diag(noise)) + 0.04*np.eye(len(noise))
    # Directions with consistent repeated signs relative to their overall variance carry more weight.
    var, axis = eigh(noise,np.cov(a.T)+0.01*np.eye(a.shape[1]))
    signal = np.sqrt(np.maximum(1.-var,0.05)/np.maximum(var,0.08))
    a=(a@axis)*signal
    b=(b@axis)*signal
    d=cdist(b,a,"cosine")
    out=np.full((len(query),int(bank.label_id.max())+1),np.inf)
    for j,label in enumerate(bank.label_id):
        out[:,label]=np.minimum(out[:,label],d[:,j])
    return out


def predict(bank,query,features,ckpt,mapping):
    assert set(bank.sequence_id).isdisjoint(query.sequence_id)
    d=distances(bank,query,features)
    p=bilstm(ckpt,query,len(mapping))
    def relative(cost):
        low=cost.min(axis=1,keepdims=True)
        return (cost-low)/np.maximum(np.partition(cost,9,axis=1)[:,9:10]-low,1e-6)
    return {"bilstm":p.argmax(axis=1),"metric":d.argmin(axis=1),
            "hybrid":(relative(d)+relative(-np.log(p.clip(1e-20)))).argmin(axis=1)}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    _,train,test,mapping=load_aida_tables(DATA)
    _,old,former,old_map=load_aida_tables("aida-2026-nsl-semifinal")
    assert old_map==mapping
    qtest=test[test.task_type=="recognition"]
    features={p:views(describe(p)) for p in pd.concat([train.path,qtest.path]).unique()}
    signs={i:s for s,i in mapping.items()}
    splits=make_cv_splits(train,strategy="multishot_cv",n_folds=5,seed=42)
    runs=[]
    for f, root in enumerate([FINALS,FINALS/"overnight"]):
        fit,va=splits[f]
        runs.append((f"fold{f}",train.iloc[fit],train.iloc[va],root/f"bilstm/track2/fold{f}_best.pt"))
    retro=train[train.sequence_id.isin(former.sequence_id)]
    runs.append(("former_semifinal_test",old,retro,Path("outputs/bilstm_track2/track2_full/seed42_final.pt")))
    report={}
    for name,bank,query,ckpt in runs:
        results=predict(bank,query,features,ckpt,mapping)
        report[name]={}
        for method,indices in results.items():
            words=[signs[i] for i in indices]
            score=compute_track2_metrics(words,query.sign.tolist(),data_dir=DATA)["t2_score"]
            report[name][method]=dict(score=score,correct=int((query.sign==words).sum()),n=len(query))
        print(name,report[name],flush=True)
    (OUT/"metric_validation.json").write_text(json.dumps(report,indent=2))
    choice=max(report["fold0"],key=lambda m:sum(report[f][m]["score"] for f in ("fold0","fold1")))
    if choice=="bilstm" or report["former_semifinal_test"][choice]["score"]<=report["former_semifinal_test"]["bilstm"]["score"]:
        return
    preds=predict(train,qtest,features,FINALS/"bilstm/track2_full/seed42_final.pt",mapping)
    base=pd.read_csv(BASE,keep_default_na=False)
    assert base[["sequence_id","task_type"]].equals(test[["sequence_id","task_type"]])
    mask=base.task_type=="recognition"
    assert base.loc[mask,"prediction"].tolist()==[signs[i] for i in preds["bilstm"]]
    new=base.copy()
    new.loc[mask,"prediction"]=[signs[i] for i in preds[choice]]
    load_official_metric_module(DATA)._align(base,new,"sequence_id")
    path=OUT/f"submission_covariance_{choice}.csv"
    new.to_csv(path,index=False)
    print("Saved",path,flush=True)


if __name__=="__main__":
    main()
