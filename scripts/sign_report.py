"""Create the local comparison tables and check that all recorded artifacts are present."""
import json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from sign_lab import OUT,PRIOR,ALL,log,digest


def summarize():
    events = [json.loads(line) for line in log.path.read_text().splitlines()]
    scores = defaultdict(dict)
    for e in events:
        if e['event']=='score':
            scores[e['track'],e['model']][e['split']] = e
    def value(row,key):
        return row[key]['score'] if key in row else None
    def avg(row,keys):
        return float(np.mean([value(row,k) for k in keys])) if all(k in row for k in keys) else None
    def fmt(x):
        return '—' if x is None else f'{x:.5f}'
    def table(tr):
        lines = ['| Model | F0 | F1 | Mean 0–1 | F2 | F3 | F4 | Mean 2–4 | Mean 0–4 | Replay |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for (track,name),row in sorted(scores.items(),key=lambda pair:-(avg(pair[1],ALL[:2]) or 0)):
            if track!=tr:
                continue
            cells = [value(row,k) for k in ALL[:2]]+[avg(row,ALL[:2])]+[value(row,k) for k in ALL[2:5]]
            cells += [avg(row,ALL[2:5]),avg(row,ALL[:5]),value(row,'retro')]
            lines.append('| '+name+' | '+' | '.join(map(fmt,cells))+' |')
        return lines
    lines = ['# Both tracks · detailed experiment log','',
             'Higher scores are better. A dash means there was no matching checkpoint or evaluation. Each mean weights its folds equally. '
             'The replay uses the former semifinal test labels now available for evaluation, with models trained on the former training split. '
             'It overlaps with the random folds and is reported separately.','',
             '## Track 1 · translation','',
             'All five folds use the same shuffled splits as the previous study. Each fold fits its tokenizer, sentence library and language targets on its own training examples. '
             'The translation encoders can transfer weights from recognition because the track IDs are disjoint.','',
             *table('T1'),'','## Translation with sentence signers held out','',
             'Each of the four largest signers is held out in turn. The two single-clip signers share a group. The last column scores all 281 predictions together. '
             'This split excludes the held-out signers from sentence training only. Recognition pretraining can still include those signers.','',
             '| Method | 193 clips | 40 clips | 24 clips | 22 clips | 2 clips | Pooled |','|---|---:|---:|---:|---:|---:|---:|']
    for (track,name),row in scores.items():
        if track=='T1' and 'group0' in row:
            lines.append('| '+name+' | '+' | '.join(fmt(value(row,k)) for k in [f'group{i}' for i in range(5)]+['group_pooled'])+' |')
    lines += ['','## Track 2 · recognition','',
              'Recognition keeps every one-example class in training, so the validation scores describe repeated signs. '
              'The verifiers score hand shape and motion. Dual adds BiLSTM. TCN refers to the prior dilated temporal CNN with seed 2026. '
              'Only folds 0 and 1 and the replay have matching BiLSTM weights. Models without BiLSTM can be compared across all five folds.','',
              *table('T2'),'','## How to read the model names','',
              '- **gru_base** trains a word decoder from scratch. **gru_transfer** starts with a recognition encoder. '
              '**concepts** also trains the network to predict which recurring words occur and masks 18% of decoder history tokens.',
              '- **gru_bpe** uses subwords. **gru_lexicon** mixes six isolated sign examples into each 32-example batch.',
              '- **Phrase retrieval** predicts language similarity from visual distances. **SegmentTFIDF** adds short sign embeddings. '
              '**SegmentOverlap** predicts word and character overlap. **AnatomyOverlap** uses that target without segment embeddings.',
              '- **RankFusion** combines four rankings. **DecoderRank** scores the top 12 phrases using three neural decoders. '
              '**ConfidenceGate** allows the temporal CNN decoder to generate a sentence when retrieval agreement is weak.',
              '- **Relative** normalizes each visual cue for each query against the training library. **Mixed** combines that with three original similarity models. '
              '**Decoder** adds conditional sentence scoring.',
              '- **pyramid** pools motion at several time scales. **regional** projects each hand with shared weights and the upper body separately. '
              '**regional_class** also trains a cosine classifier. The s prefix indicates the random seed.',
              '','## Reproducibility','',
              'The [event log](events.jsonl) includes timestamps, seed, model settings, loss snapshots, fold metrics, and hashes. '
              'The [audit](audit.json) includes scores recomputed with the competition metric and output checksums. '
              'Source snapshots are in the source directory. [Previous benchmark](../dec18/comparison.md).']
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n')
    audit = json.loads((OUT/'audit.json').read_text())
    for item in audit['test'].values():
        assert digest(OUT/item['file'])==item['sha256']
    for e in events:
        if e['event']=='trained' and 'path' in e:
            assert digest(e['path'])==e['sha256']
    counts = Counter(e['event'] for e in events)
    print(counts)
    (OUT/'counts.json').write_text(json.dumps(counts,indent=2))
    print('\n'.join(lines[:19]))


if __name__=='__main__':
    summarize()
