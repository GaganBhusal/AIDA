"""Log finals experiments with fixed folds and local provenance."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from finals_alignment import FINALS, DATA, DEST, load_aida_tables, make_cv_splits, bilstm
from score_finals_alignment import relative, load_official_metric_module

ROOT = FINALS/'benchmarks'
ARCHS = ['bilstm','transformer','squeezeformer','quartznet','region_stgcn']
SCREENS = ['fold0','fold1']
CHECKS = ['fold2','fold3','fold4']
ALL = SCREENS + CHECKS + ['retro']


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


class Ledger:
    def __init__(self,folder):
        self.folder = folder
        folder.mkdir(parents=True,exist_ok=True)
        self.path = folder/'events.jsonl'
        self.started = time.monotonic()

    def add(self,event,**fields):
        record = dict(time=datetime.now(timezone.utc).isoformat(),event=event,
                      elapsed_s=round(time.monotonic()-self.started,2),**fields)
        with self.path.open('a') as f:
            f.write(json.dumps(record,allow_nan=False)+'\n')
        if event in ('score','failure','start','finish','fit'):
            print(event,fields.get('model',''),fields.get('split',''),fields.get('score',''),flush=True)

    def summarize(self):
        scores = defaultdict(dict)
        for line in self.path.read_text().splitlines():
            r = json.loads(line)
            if r['event']=='score':
                scores[r['track'],r['model']][r['split']] = r['score']
        def avg(row,names):
            return sum(row[k] for k in names)/len(names) if all(k in row for k in names) else None
        lines = ['# Finals experiment log','',
                 'Higher is better. A dash means no matching result. Each row uses the latest recorded run for that recipe.',
                 'Folds 0 and 1 screen models. Folds 2 to 4 check other clips. Retro replays the former semifinal test and overlaps with the folds.',
                 'The two verifiers compare hand anatomy and motion. The original dual candidate combines both with BiLSTM.',
                 'All uses every available training clip. One uses one random example per class for the new encoder and its reference set. '
                 'In combinations, previously trained components keep their original data. New encoders averages BiGRU, DilatedTCN and ConvAttention. '
                 '3 encoders averages BiLSTM, Transformer and Squeezeformer. 5 encoders adds QuartzNet and region-aware ST-GCN.',
                 'A plus sign combines locally scaled model scores. Dual adds BiLSTM and the two verifiers. Folds 2–4 have no matching BiLSTM checkpoint. '
                 'The default seed is 42. Three-seed rows average predictions across 42, 137 and 2026 before scoring.',
                 'Recognition keeps one-shot classes in training. Translation uses shuffled five-fold splits. '
                 'Prior best-epoch checkpoints used their validation fold for selection.','']
        for track in ('T2','T1'):
            lines += [f'## {track}', '', '| Recipe | F0 | F1 | Mean 0–1 | F2 | F3 | F4 | Mean 2–4 | Retro |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            rows = [(k[1],v) for k,v in scores.items() if k[0]==track]
            for model,v in sorted(rows,key=lambda item: -(avg(item[1],SCREENS) or 0)):
                values = [v.get(f) for f in SCREENS]+[avg(v,SCREENS)]+[v.get(f) for f in CHECKS]+[avg(v,CHECKS),v.get('retro')]
                lines.append('| '+model+' | '+' | '.join('—' if x is None else f'{x:.5f}' for x in values)+' |')
            lines.append('')
        lines += ['## Files','','events.jsonl records configurations, split hashes, source checkpoints, training losses, '
                  'metrics, errors and timestamps. The NPZ files hold local scores for reproducing comparisons. '
                  'Only local metrics are shown.']
        path = self.folder/'comparison.md'
        tmp = path.with_suffix('.'+str(os.getpid())+'.tmp')
        tmp.write_text('\n'.join(lines)+'\n')
        tmp.replace(path)


class Benchmark:
    def __init__(self,log):
        self.log = log
        _,self.train,_,self.mapping = load_aida_tables(DATA)
        self.labels = self.train.label_id.to_numpy()
        self.metric = load_official_metric_module(DATA)
        self.splits = dict(zip(ALL[:5],make_cv_splits(self.train,strategy='multishot_cv',n_folds=5,seed=42)))
        retro = np.load(DEST/'retro.npz')
        self.splits['retro'] = retro['fit'],retro['valid']
        assert self.train.sequence_id.is_unique and self.train.path.is_unique
        assert np.array_equal(np.load(DEST/'features.npz')['ids'][:len(self.train)],self.train.sequence_id.to_numpy(dtype=str))
        for name,(fit,valid) in self.splits.items():
            assert len(np.unique(np.r_[fit,valid]))==len(fit)+len(valid)==len(self.train)
            assert set(self.labels[fit])==set(self.mapping.values())
            if name in SCREENS+['retro']:
                stored = np.load(DEST/f'{name}.npz')
                assert np.array_equal(stored['fit'],fit) and np.array_equal(stored['valid'],valid)
            self.log.add('split',split=name,n_fit=len(fit),n_valid=len(valid),
                         hash=hashlib.sha256(fit.tobytes()+valid.tobytes()).hexdigest())
        assert len(np.unique(np.concatenate([self.splits[f][1] for f in ALL[:5]])))==self.train.label_id.duplicated(keep=False).sum()

    def score(self,model,split,scores,**meta):
        valid = self.splits[split][1]
        assert scores.shape==(len(valid),len(self.mapping)) and np.isfinite(scores).all()
        pred,ref = scores.argmax(1).tolist(),self.labels[valid].tolist()
        acc = self.metric._accuracy(pred,ref)
        f1 = self.metric._macro_f1(pred,ref)
        score = self.metric.T2_ACCURACY_WEIGHT*acc + self.metric.T2_MACRO_F1_WEIGHT*f1
        self.log.add('score',track='T2',model=model,split=split,score=score,accuracy=acc,macro_f1=f1,
                     correct=sum(a==b for a,b in zip(pred,ref)),n=len(ref),**meta)
        return score

    def history(self):
        for name in ALL:
            p = DEST/f'{name}_dual.npz'
            dual = np.load(p)
            self.score('Two verifiers',name,dual['joint'],source=str(p))
            if 'three_way' in dual:
                self.score('Original dual',name,dual['three_way'],source=str(p))
        for path in ['translation_audit/scores.json','translation_comparison/comparison.json',
                     'motion_match/pair_validation.json','fewshot/validation.json','offline_bilstm/comparison.json']:
            p = FINALS/path
            data = json.loads(p.read_text())
            def record(model,split,value,track='T2'):
                self.log.add('score',track=track,model=model,split=split,score=value,source=str(p),imported=True)
            if path.startswith('translation_audit'):
                for arch,rows in data.items():
                    for fold,item in rows.items():
                        record(arch,'fold'+fold,item['t1_score'],'T1')
            elif path.startswith('translation_comparison'):
                for fold,rows in data.items():
                    for arm,item in rows.items():
                        record('Squeezeformer last epoch '+arm,'fold'+fold,item['t1_score'],'T1')
            elif path.startswith('offline'):
                for f in SCREENS:
                    for arm in ('online','offline'):
                        record('BiLSTM single speed '+arm,f,data[f][arm])
            else:
                for f,row in data.items():
                    key = 'retro' if f=='former_semifinal_test' else f
                    if path.startswith('motion'):
                        record('Previous public recipe',key,row['combined']['score'])
                    else:
                        record('Episodic CNN',key,row)
        self.log.summarize()

    def checkpoints(self):
        for f in SCREENS+['retro']:
            valid = self.splits[f][1]
            dual = np.load(DEST/f'{f}_dual.npz')
            retrieval = dual['shape']+dual['motion']
            nets = {}
            for name in ARCHS+['offline_bilstm']:
                arch = 'bilstm' if name=='offline_bilstm' else name
                if f=='retro':
                    if name not in ARCHS[:3]:
                        continue
                    ckpt = Path('outputs')/f'{name}_track2/track2_full/seed42_final.pt'
                elif name=='offline_bilstm':
                    ckpt = FINALS/f'offline_bilstm/{f}/offline/bilstm/track2/{f}_best.pt'
                else:
                    root = FINALS if f=='fold0' and arch in ARCHS[:3] else FINALS/'overnight'
                    ckpt = root/arch/f'track2/{f}_best.pt'
                state = torch.load(ckpt,map_location='cpu',weights_only=False)
                cfg = state['config']
                assert cfg['model']['backbone']==arch
                if f!='retro':
                    assert cfg['train']['seed']==42 and cfg['data']['split_strategy']=='multishot_cv' and cfg['data']['n_folds']==5
                self.log.add('checkpoint',model=name,split=f,path=str(ckpt),sha256=digest(ckpt),
                             epoch=state.get('epoch'),config=cfg,scales=[.85,1.,1.15])
                del state
                probs = bilstm(ckpt,self.train.iloc[valid],len(self.mapping))
                net = relative(np.log(np.maximum(probs,1e-20)))
                if name=='bilstm':
                    assert np.allclose(net+retrieval,dual['three_way'],atol=.001)
                nets[name] = net
                self.score(name,f,net)
                self.score(name+' + verifiers',f,net+retrieval)
                np.savez(self.log.folder/f'{f}_{name}.npz',scores=net,valid=valid)
                self.log.summarize()
            for group in (ARCHS[:3],ARCHS):
                if set(group)<=nets.keys():
                    avg = np.mean([nets[k] for k in group],axis=0)
                    self.score(f'{len(group)} encoders',f,avg)
                    self.score(f'{len(group)} encoders + verifiers',f,avg+retrieval)
            self.log.summarize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['checkpoints','encoders','report'])
    parser.add_argument('--run',required=True)
    parser.add_argument('--steps',type=int,default=450)
    args = parser.parse_args()
    assert Path(args.run).name==args.run and args.run not in ('.','..')
    log = Ledger(ROOT/args.run)
    if args.stage=='report':
        log.summarize()
        return
    log.add('start',stage=args.stage,seed=42,argv=sys.argv,torch=str(torch.__version__),
            revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            files={str(p):digest(p) for p in [Path(__file__),DATA/'train_t2.csv',DATA/'train_t1.csv',
                   DEST/'features.npz',*Path('scripts').glob('finals_encoder_sweep.py')]})
    try:
        suite = Benchmark(log)
        if args.stage=='checkpoints':
            suite.history()
            suite.checkpoints()
        else:
            from finals_encoder_sweep import run
            run(suite,args.steps)
        log.add('finish',stage=args.stage)
    except BaseException:
        log.add('failure',stage=args.stage,error=traceback.format_exc())
        raise
    finally:
        log.summarize()


if __name__=='__main__':
    main()
