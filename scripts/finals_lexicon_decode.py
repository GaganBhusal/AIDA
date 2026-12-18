"""Validate a training-vocabulary beam decoder for the BiLSTM translator."""
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from aida_nsl.config import load_config
from aida_nsl.data.aida_dataset import NSLContinuousDataset, collate_continuous_batch, load_aida_tables
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.data.tokenizer import DevanagariBPETokenizer
from aida_nsl.evaluation.submission import _resolve_ckpt_configs, _predict_t1_joint_tta, _mbr_consensus_select
from aida_nsl.models.track1_model import Track1Translator
from aida_nsl.training.metrics import compute_track1_metrics, load_official_metric_module


ROOT = Path("outputs/finals")
OUT = ROOT / "motion_match"
DATA = ROOT / "data/final-public"
BASE = ROOT / "submissions/submission_bilstm_beam3.csv"


def transitions(phrases, tok):
    children = [dict()]
    terminal = set()
    for word in sorted({w for phrase in phrases for w in phrase.split()}):
        tokens = tok.encode(word)
        if not tokens or tok.UNK_ID in tokens:
            continue
        node = 0
        for token in tokens:
            if token not in children[node]:
                children[node][token] = len(children)
                children.append({})
            node = children[node][token]
        terminal.add(node)
    assert terminal
    moves = []
    for node, edges in enumerate(children):
        next_nodes = edges.copy()
        if node in terminal:
            # Every word starts with a SentencePiece word-boundary token.
            next_nodes.update(children[0])
            next_nodes[tok.EOS_ID] = 0
        moves.append(next_nodes)
    return moves, terminal


def lex_beam(model, memory, mask, tok, moves, terminal, max_len, width=5):
    beams = [(0., (tok.BOS_ID,), 0)]
    finished = []
    for _ in range(max_len-1):
        tokens = torch.tensor([seq for _,seq,_ in beams],device=memory.device)
        count = len(beams)
        logits = model.decode_step(tokens,memory.expand(count,-1,-1),mask.expand(count,-1))
        probs = logits[:,-1].float().log_softmax(dim=-1).cpu().numpy()
        expanded=[]
        for i,(acc,seq,node) in enumerate(beams):
            for token,next_node in moves[node].items():
                total = acc + float(probs[i,token])
                if token == tok.EOS_ID:
                    finished.append((total/(len(seq)**0.5),seq+(token,)))
                else:
                    expanded.append((total,seq+(token,),next_node))
        if not expanded:
            break
        beams=sorted(expanded,reverse=True)[:width]
        # Future log probabilities are <= 0. This is an optimistic length-normalized bound.
        if finished and max(finished)[0] >= beams[0][0]/(max_len**0.5):
            break
    if not finished:
        complete=[b for b in beams if b[2] in terminal]
        result=tok.decode(max(complete or beams)[1])
        return result, result
    candidates=sorted(finished, reverse=True)[:12]
    best_attention=tok.decode(candidates[0][1])
    targets=[sequence[1:-1] for _,sequence in candidates]
    logp=model.ctc_head(memory[:,mask[0]]).log_softmax(-1).transpose(0,1)
    logp=logp.expand(-1,len(targets),-1).contiguous()
    lengths=torch.tensor([len(target) for target in targets])
    flat=torch.tensor([t for target in targets for t in target],dtype=torch.long)
    ctc=-torch.nn.functional.ctc_loss(logp,flat,torch.full_like(lengths,logp.shape[0]),
                                       lengths,blank=tok.PAD_ID,reduction="none")
    if ctc.isfinite().any():
        centered=(ctc-ctc.max())/max(1.,float(lengths.float().median())**0.5)
        score=torch.tensor([s for s,_ in candidates])+0.25*centered
        best_ctc=tok.decode(candidates[int(score.argmax())][1])
    else:
        best_ctc=best_attention
    return best_attention,best_ctc


@torch.inference_mode()
def decode(ckpt, fit, query, with_baseline):
    assert set(fit.sequence_id).isdisjoint(query.sequence_id)
    state=torch.load(ckpt,map_location="cpu",weights_only=False)
    cfg=_resolve_ckpt_configs(state,load_config(ROOT/"configs/bilstm-track1.yaml"))
    tok=DevanagariBPETokenizer(state["tokenizer_model"])
    model=Track1Translator(830,tok.vocab_size,cfg.model,pad_id=tok.PAD_ID).eval()
    missing,extras=model.load_state_dict(state["model_state_dict"],strict=False)
    assert not missing and all(k.startswith("signer_head.") for k in extras)
    moves,terminal=transitions(fit.phrase,tok)
    ds=NSLContinuousDataset(query.reset_index(drop=True),cfg.data,tokenizer=tok,is_train=False)
    loader=DataLoader(ds,batch_size=cfg.train.batch_size,collate_fn=collate_continuous_batch)
    predictions=defaultdict(list)
    for batch in loader:
        x,mask=batch["features"],batch["mask"]
        if with_baseline:
            seqs=model.beam_search_decode(x,mask,tok.BOS_ID,tok.EOS_ID,cfg.model.max_decode_len,3)
            predictions["beam3"].extend(tok.decode(seq) or "अ" for seq in seqs)
        mem,mm,_=model.encode(x,mask)
        for i in range(len(x)):
            pred=lex_beam(model,mem[i:i+1],mm[i:i+1],tok,moves,terminal,cfg.model.max_decode_len)
            predictions["lexicon"].append(pred[0])
            predictions["lexicon_ctc"].append(pred[1])
    if with_baseline:
        joint = _predict_t1_joint_tta([model], query, cfg, tok, torch.device("cpu"))
        metric = load_official_metric_module(DATA)
        predictions["public_recipe"] = [
            _mbr_consensus_select([beam] + joint[sid] * 2, metric)
            for beam, sid in zip(predictions["beam3"], query.sequence_id.astype(str))
        ]
    return predictions


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train,_,test,_=load_aida_tables(DATA)
    folds=make_cv_splits(train,strategy="kfold",n_folds=5,seed=42)
    report={}
    for f,root in [(0,ROOT),(1,ROOT/"overnight")]:
        a,b=folds[f]
        fit,valid=train.iloc[a],train.iloc[b]
        preds=decode(root/f"bilstm/track1/fold{f}_best.pt",fit,valid,True)
        report[f"fold{f}"]={}
        for method,text in preds.items():
            stats=compute_track1_metrics(text,valid.phrase.tolist(),data_dir=DATA)
            report[f"fold{f}"][method]={k:stats[k] for k in ("t1_score","bleu4","rouge_l","chrf++")}
        print(f,report[f"fold{f}"],flush=True)
    (OUT/"lexicon_validation.json").write_text(json.dumps(report,indent=2))
    methods=[m for m in ("lexicon","lexicon_ctc") if all(r[m]["t1_score"]>r["public_recipe"]["t1_score"] for r in report.values())]
    if not methods:
        print("Keeping original translations",flush=True)
        return
    method=max(methods,key=lambda m:sum(r[m]["t1_score"] for r in report.values()))
    valid=test[test.task_type=="translation"]
    preds=decode(ROOT/"bilstm/track1_full/seed42_final.pt",train,valid,True)
    sub=pd.read_csv(BASE,keep_default_na=False)
    assert sub[["sequence_id","task_type"]].equals(test[["sequence_id","task_type"]])
    matches=sum(a==b for a,b in zip(preds["public_recipe"],sub.loc[sub.task_type=="translation","prediction"]))
    print("Original beam3 translations reproduced:",matches,"/",len(valid),flush=True)
    assert matches == len(valid)
    new=sub.copy()
    new.loc[new.task_type=="translation","prediction"]=preds[method]
    assert new.prediction.str.strip().ne("").all()
    load_official_metric_module(DATA)._align(sub,new,"sequence_id")
    new.to_csv(OUT/"submission_lexicon.csv",index=False)
    print("Saved",method,"translations",flush=True)


if __name__=="__main__":
    main()
