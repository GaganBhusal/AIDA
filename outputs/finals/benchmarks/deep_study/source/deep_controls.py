"""Check exact duplicate features, vocabulary limits and length-matched negative controls."""
from collections import Counter, defaultdict
import hashlib
import json
import numpy as np
from deep_data import OUT, LOG, digest, data, norm, tables, FOLDS
from stream_evaluate import components, metric_stats, score


def shuffle_test(text, refs, rng):
    buckets = defaultdict(list)
    for i,p in enumerate(text):
        buckets[len(p.split())].append(i)
    keep = [i for group in buckets.values() if len(group)>1 for i in group]
    real = score([text[i] for i in keep], [refs[i] for i in keep])
    stats = np.zeros((500,12))
    for group in buckets.values():
        n = len(group)
        if n < 2:
            continue
        pairs = np.stack([components([text[j] for j in group],[refs[i]]*n) for i in group])
        order = rng.random((500,n)).argsort(1)
        nxt = np.roll(order,1,axis=1)
        assert np.all(nxt != order)
        stats += pairs[order,nxt].sum(1)
    sims = metric_stats(stats,len(keep))
    return dict(n=len(keep),actual=real,shuffled=float(sims.mean()),high=float(np.quantile(sims,.975)))


def run():
    a,b,_,splits,former = tables()
    rng = np.random.default_rng(108)
    stats = {}
    for task in ('T1','T2'):
        x = data(task)['x']
        keys = Counter(hashlib.sha256(row.tobytes()).hexdigest() for row in x)
        stats[task] = dict(clips=len(x), duplicate_feature_rows=len(x)-len(keys))
    rows = {}
    for f in FOLDS+['retro']:
        fit,val = splits[f]
        p = json.loads((OUT/f'{f}_t1.json').read_text())
        train = set(map(norm,a.iloc[fit].phrase))
        singles = {norm(s) for s in b.iloc[former if f=='retro' else np.arange(len(b))].sign if len(norm(s).split())==1}
        words = set(' '.join(train).split())
        refs = [norm(t) for t in a.iloc[val].phrase]
        y = Counter(' '.join(refs).split())
        row = dict(tokens=sum(y.values()), unseen=sum(y[w] for w in y.keys()-words),
                   impossible=sum(y[w] for w in y.keys()-words-singles), seen_sentences=sum(t in train for t in refs))
        for m in ('previous','length_search','blend'):
            pred = list(map(norm,p[m]))
            hits = [sum((Counter(u.split()) & Counter(t.split())).values()) for u,t in zip(pred,refs)]
            row[m] = dict(exact_new=sum(u==t and t not in train for u,t in zip(pred,refs)),
                          no_word=sum(z==0 for z in hits), token_hits=sum(hits),
                          lengths=sum(len(u.split())==len(t.split()) for u,t in zip(pred,refs)))
        row['shuffle'] = shuffle_test(p['length_search'],refs,rng)
        rows[f] = row
    stats['text'] = rows
    out = OUT/'controls.json'
    out.write_text(json.dumps(stats,indent=2))
    LOG.add('controls',sha256=digest(out),source=digest(__file__))
    print(stats['T1'],stats['T2'])
    for k in ('tokens','unseen','impossible','seen_sentences'):
        print(k,sum(rows[f][k] for f in FOLDS))
    for m in ('previous','length_search','blend'):
        print(m,{k:sum(rows[f][m][k] for f in FOLDS) for k in rows['fold0'][m]})
    print('same-length replay swap',rows['retro']['shuffle'])


if __name__=='__main__':
    run()
