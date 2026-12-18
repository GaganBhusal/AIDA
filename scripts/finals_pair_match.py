"""Fit a sign-pair verifier exclusively on the recognition references of each split."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from scipy.special import logsumexp

from finals_motion_match import (BASE, DATA, FINALS, OUT, bilstm, describe, load_aida_tables,
                                load_official_metric_module, make_cv_splits, compute_track2_metrics)
from pathlib import Path


def views(sequence):
    # describe() stores the active and supporting hand in separate coordinate blocks.
    blocks = []
    for offset in [0, 125]:
        pose = sequence[:, offset:offset+60].reshape(len(sequence),20,3)
        bones = sequence[:, offset+60:offset+120].reshape(len(sequence),20,3)
        hand = np.concatenate([np.zeros_like(pose[:, :1]), pose], axis=1)
        fingers = [4,8,12,16,20]
        tips = hand[:, fingers]
        palm = hand[:, [1,5,9,13,17]]
        pairs = np.triu_indices(5,1)
        spread = (tips[:,:,None]-tips[:,None,:])[:,pairs[0],pairs[1]]
        configuration = np.concatenate([np.linalg.norm(tips,axis=-1), np.linalg.norm(tips-palm,axis=-1),
                                        np.linalg.norm(spread,axis=-1)],axis=1)
        blocks.extend([pose.reshape(len(sequence),-1), bones.reshape(len(sequence),-1),
                       sequence[:, offset+120:offset+122], sequence[:,offset+122:offset+124], configuration])
    blocks.append(sequence[:,-2:])
    # Average short windows and also compare temporal variability and motion magnitudes.
    output=[]
    for block in blocks:
        output.append(block.mean(axis=0))
        output.append(np.stack([part.mean(axis=0) for part in np.array_split(block,4)]).ravel())
        output.append(np.concatenate([block.std(axis=0),np.abs(np.diff(block,axis=0)).mean(axis=0)]))
    return output


def pair_features(bank, query, exclude=None):
    features=[]
    for x,y in zip(bank,query):
        dist = np.sqrt(cdist(y,x,"sqeuclidean")/x.shape[1]).astype(np.float32)
        if exclude is not None:
            dist[np.arange(len(exclude)),exclude]=np.inf
        local = np.partition(dist, 9, axis=1)[:,9:10]
        features.append(np.log1p(np.minimum(dist / np.maximum(local,1e-5),30)))

    return np.stack(features,axis=-1)


def verify(bank, query, all_views, n_classes, ckpt):
    assert set(bank.sequence_id).isdisjoint(query.sequence_id)
    bank_views = [np.stack(xs) for xs in zip(*(all_views[p] for p in bank.path))]
    multi = np.flatnonzero(bank.label_id.duplicated(keep=False))
    # Optimize the probability of retrieving a different recording of the same sign.
    # Nonnegative weights keep "further apart" from becoming evidence of a match.
    features = pair_features(bank_views, [x[multi] for x in bank_views], multi)
    labels = bank.label_id.to_numpy()
    targets = labels[multi, None] == labels[None, :]
    targets[np.arange(len(multi)), multi] = False
    assert targets.any(axis=1).all()
    prior = np.full(features.shape[-1], 1.0, dtype=np.float64)
    def objective(weights):
        scores = -(features @ weights.astype(np.float32))
        scores[np.arange(len(multi)), multi] = -np.inf
        pos = np.where(targets, scores, -np.inf)
        total = logsumexp(scores, axis=1, keepdims=True)
        hit = logsumexp(pos, axis=1, keepdims=True)
        probdiff = np.exp(pos-hit) - np.exp(scores-total)
        delta = weights-prior
        grad = np.einsum("ij,ijk->k", probdiff, features, optimize=True)/len(multi)
        return float((total-hit).mean() + 0.03 * (delta @ delta)), grad + 0.06*delta
    fitted = minimize(objective, prior, jac=True, method="L-BFGS-B", bounds=[(0.,12.)]*len(prior))
    if not np.isfinite(fitted.fun):
        raise ValueError("Nonfinite retrieval loss")
    del features
    qviews=[np.stack(xs) for xs in zip(*(all_views[p] for p in query.path))]
    probabilities=bilstm(ckpt,query,n_classes)
    rows=[]
    for i in range(0,len(query),16):
        feature=pair_features(bank_views,[x[i:i+16] for x in qviews])
        score = -(feature @ fitted.x.astype(np.float32))
        out=np.full((len(score),n_classes),-np.inf)
        for j,label in enumerate(labels):
            out[:,label]=np.maximum(out[:,label],score[:,j])
        rows.append(out)
    pair=np.concatenate(rows)
    def centered(score):
        best=score.max(axis=1,keepdims=True)
        other=np.partition(score,-10,axis=1)[:,-10:-9]
        return (score-best)/np.maximum(best-other,1e-6)
    return {"bilstm":probabilities.argmax(axis=1),"verifier":pair.argmax(axis=1),
            "combined":(centered(pair)+centered(np.log(probabilities.clip(1e-20)))).argmax(axis=1)}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    _, train, test, mapping=load_aida_tables(DATA)
    _, old, former, old_mapping=load_aida_tables("aida-2026-nsl-semifinal")
    assert mapping==old_mapping
    test_rec=test[test.task_type=="recognition"]
    paths=pd.concat([train.path,test_rec.path]).unique()
    all_views={p:views(describe(p)) for p in paths}
    labels={i:s for s,i in mapping.items()}
    splits=make_cv_splits(train,strategy="multishot_cv",n_folds=5,seed=42)
    runs=[(f"fold{f}",train.iloc[tr],train.iloc[va],root/f"bilstm/track2/fold{f}_best.pt")
          for f,((tr,va),root) in enumerate(zip(splits,[FINALS,FINALS/"overnight"]))]
    retro=train[train.sequence_id.isin(former.sequence_id)]
    assert len(retro)==123
    runs.append(("former_semifinal_test",old,retro,Path("outputs/bilstm_track2/track2_full/seed42_final.pt")))
    report={}
    for name,bank,query,ckpt in runs:
        preds=verify(bank,query,all_views,len(mapping),ckpt)
        report[name]={}
        for method,indices in preds.items():
            words=[labels[i] for i in indices]
            score=compute_track2_metrics(words,query.sign.tolist(),data_dir=DATA)["t2_score"]
            report[name][method]=dict(score=score,correct=int((query.sign==words).sum()),n=len(query))
        print(name,report[name],flush=True)
    (OUT/"pair_validation.json").write_text(json.dumps(report,indent=2))
    method=max(report["fold0"],key=lambda m:sum(report[f][m]["score"] for f in ("fold0","fold1")))
    if method=="bilstm" or report["former_semifinal_test"][method]["score"]<=report["former_semifinal_test"]["bilstm"]["score"]:
        print("Second-fold average and retrospective gain not both confirmed")
        return
    preds=verify(train,test_rec,all_views,len(mapping),FINALS/"bilstm/track2_full/seed42_final.pt")
    base=pd.read_csv(BASE,keep_default_na=False)
    assert base[["sequence_id","task_type"]].equals(test[["sequence_id","task_type"]])
    mask=base.task_type=="recognition"
    assert base.loc[mask,"prediction"].tolist()==[labels[i] for i in preds["bilstm"]]
    new=base.copy()
    new.loc[mask,"prediction"]=[labels[i] for i in preds[method]]
    load_official_metric_module(DATA)._align(base,new,"sequence_id")
    path=OUT/f"submission_{method}.csv"
    new.to_csv(path,index=False)
    print("Saved",path,"with",int((base.prediction!=new.prediction).sum()),"changes",flush=True)


if __name__=="__main__":
    main()
