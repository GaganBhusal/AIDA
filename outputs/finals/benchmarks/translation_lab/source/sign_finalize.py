"""Reconstruct both tasks from saved fold outputs. Verify local CSVs with the official scorer."""
from collections import defaultdict, Counter
import json
import numpy as np
import pandas as pd
from sign_lab import (OUT,PRIOR,DEST,DATA,ALL,Benchmark,load_aida_tables,log,digest,
                      stage,t1_splits,compute_track1_metrics)


def recorded():
    return [json.loads(line) for line in log.path.read_text().splitlines()]


def read_text(f,model):
    return json.loads((OUT/f'{f}_{model}.json').read_text())


def main():
    suite = Benchmark(log)
    metric = suite.metric
    train,rec,test,mapping = load_aida_tables(DATA)
    inv = {i:w for w,i in mapping.items()}
    splits = t1_splits(train)
    test_tr = test.task_type=='translation'
    splits['test'] = np.arange(len(train)),np.arange(len(train),len(train)+test_tr.sum())
    suite.splits['test'] = np.arange(len(rec)),np.arange(len(rec),len(rec)+(~test_tr).sum())
    results = {}
    expected = {(r['model'],r['split']):r['score'] for r in recorded() if r['event']=='score'}
    groupings = [('agreement','Agreement','regional s42 + TCN + dual'),
                 ('relative','RelativeDecoder','regional s42 + TCN + dual'),
                 ('primary','DecoderRank','regional s42 + TCN + dual'),
                 ('retrieval','RankFusion','regional s42 + TCN + dual'),
                 ('translation_only','DecoderRank','TCN 2026 + dual'),
                 ('agreement_translation_only','Agreement','TCN 2026 + dual'),
                 ('recognition_only','previous','regional s42 + TCN + dual')]
    baseline = pd.read_csv(PRIOR/'submission_tcn_seed2026_dual.csv',keep_default_na=False,dtype=str)
    sample = pd.read_csv(DATA/'sample_submission.csv',keep_default_na=False,dtype=str)
    assert baseline.iloc[:,:2].equals(sample.iloc[:,:2])
    assert baseline.iloc[:,:2].equals(test[['sequence_id','task_type']].astype(str))
    for f in ['fold0','fold1','retro','test']:
        a,b = splits[f]
        c,d = suite.splits[f]
        tcn = np.load(PRIOR/f'{f}_DilatedTCN_all_s2026.npz')
        regional = np.load(OUT/f'recognizers/{f}_regional_42.npz')
        dual = np.load(DEST/f'{f}_dual.npz')
        assert np.array_equal(tcn['valid'],d) and np.array_equal(regional['valid'],d)
        base = tcn['scores']+dual['three_way']
        scores = {'TCN 2026 + dual':base,'regional s42 + TCN + dual':base+regional['scores']}
        results[f] = {}
        if f!='test':
            solution = pd.DataFrame(dict(sequence_id=train.iloc[b].sequence_id.tolist()+rec.iloc[d].sequence_id.tolist(),
                task_type=['translation']*len(b)+['recognition']*len(d),
                prediction=train.iloc[b].phrase.tolist()+rec.iloc[d].sign.tolist()))
        else:
            assert baseline[~test_tr].prediction.tolist()==[inv[i] for i in base.argmax(1)]
        for tag,t1,t2 in groupings:
            if t1=='previous' and f!='test':
                continue
            text = read_text(f,t1) if t1!='previous' else baseline[test_tr].prediction.tolist()
            signs = [inv[i] for i in scores[t2].argmax(1)]
            assert len(text)==len(b) and len(signs)==len(d) and all(s.strip() for s in text)
            if t1!='previous':
                assert set(text)<=set(train.iloc[a].phrase)
            if f!='test':
                sub = solution.copy()
                sub['prediction'] = text+signs
                components = metric.compute_components(solution,sub)
                assert abs(components['t1']-expected[t1,f])<1e-7 and abs(components['t2']-expected[t2,f])<1e-7
                results[f][tag] = components
                log.add('combined',split=f,model=tag,metrics=components)
            else:
                sub = baseline.copy()
                sub.loc[test_tr,'prediction'] = text
                sub.loc[~test_tr,'prediction'] = signs
                assert len(sub)==174 and sub.sequence_id.is_unique and list(sub.columns)==list(sample.columns)
                assert sub.iloc[:,:2].equals(sample.iloc[:,:2]) and sub.loc[~test_tr,'prediction'].isin(mapping).all()
                assert (test_tr.sum(),(~test_tr).sum())==(50,124)
                metric._align(sample,sub,'sequence_id')
                path = OUT/f'submission_{tag}.csv'
                sub.to_csv(path,index=False)
                assert pd.read_csv(path,dtype=str,keep_default_na=False).equals(sub)
                changes = (sub.prediction!=baseline.prediction).groupby(sub.task_type).sum().to_dict()
                results[f][tag] = dict(file=path.name,sha256=digest(path),changes=changes,
                                       unique_translations=len(set(text)),max_repeat=max(Counter(text).values()),translation=t1,recognition=t2)
                log.add('export',model=tag,rows=len(sub),**results[f][tag])
    preds,refs = [],[]
    seen,words,overlap = 0,0,0
    for f in ALL[:5]:
        fit,val = splits[f]
        vocab = set(' '.join(train.iloc[fit].phrase).split())
        sentences = train.iloc[val].phrase.tolist()
        tokens = ' '.join(sentences).split()
        words += len(tokens)
        seen += sum(w in vocab for w in tokens)
        overlap += sum(s in set(train.iloc[fit].phrase) for s in sentences)
        preds.extend(read_text(f,'Agreement'))
        refs.extend(sentences)
    assert len(preds)==len(train)
    results['diagnostics'] = dict(model='Agreement',unseen_tokens=words-seen,total_tokens=words,exact_phrase_overlap=overlap,
        pooled_translation=compute_track1_metrics(preds,refs,data_dir=DATA),
        shuffled_mean=float(np.mean([compute_track1_metrics(preds,refs[j:]+refs[:j],data_dir=DATA)['t1_score'] for j in range(1,21)])))
    (OUT/'audit.json').write_text(json.dumps(results,indent=2))
    print(json.dumps({k:v.get('agreement',v) for k,v in results.items()},indent=2))


if __name__=='__main__':
    with stage('submission_audit',__file__):
        main()
