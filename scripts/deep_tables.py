"""Rebuild the numerical appendix from the signed-off predictions."""
from statistics import mean
import json
from deep_data import OUT, LOG, FOLDS, GROUPS, digest


def read(name):
    return json.loads((OUT/name).read_text())


def report():
    t = read('t1_results.json')
    a = read('audit.json')
    paired = read('matched.json')
    r = paired['recognition']
    density = read('density.json')
    novel = read('novel.json')
    strict1, strict2 = read('strict_T1.json'), read('strict_T2.json')
    size = read('length.json')
    events = [json.loads(line) for line in (OUT/'events.jsonl').read_text().splitlines()]
    lines = ['# AIDA finals · numerical appendix', '',
             'Local competition scores. Higher is better except for length error. Folds have equal weight. A dash means a run was unavailable. See the [methods](METHODS.md) and [decision](RESULTS.md).', '']

    def section(name, headers, note=''):
        lines.extend(['', '## '+name, '', note, '', '| Model or split | '+' | '.join(headers)+' |', '|---|'+'---:|'*len(headers)])
    def row(name, values):
        def fmt(v):
            return '—' if v is None else str(v) if isinstance(v,(int,str)) else f'{v:.5f}'
        lines.append('| '+name+' | '+' | '.join(map(fmt,values))+' |')
    def summary(values):
        return [*values, mean(values[:2]), mean(values[2:]) if None not in values else None,
                mean(values) if None not in values else None]
    columns = ['F0','F1','F2','F3','F4','F0–1','F2–4','Mean','Replay']
    for task, steps in [('T1',[150,420,750,1050,1350]),('T2',[150,450,900,1200,1500])]:
        section(task+' learning curves',list(map(str,steps)), 'Mean on folds 0 and 1 at the indicated optimizer update. Seed 943 only. Final updates determined the choice.')
        for mode in read(task+'_selection.json')['means']:
            ev = [e for e in events if e['event']=='curve' and e['track']==task and e['model']==mode
                  and e['seed']==943 and e['split'] in FOLDS[:2]]
            row(mode,[mean(e.get('score',e.get('t1_score')) for e in ev if e['step']==k) for k in steps])
    section('Track 1 translation',columns+['Signer pool'], 'The last column withholds signers from sentences only. The oracle uses reference lengths for diagnosis and is unavailable for submission.')
    for m,z in t.items():
        row(m,summary([z[f]['t1_score'] for f in FOLDS])+[z['retro']['t1_score'],z['group']['t1_score']])
    section('Track 1 text quality',['BLEU-4','ROUGE-L','chrF++','Exact','Adjacent repeat','New tokens','New hits','Test unique'],
            'Metric components are five-fold means. Counts cover 281 held-out sentences. New tokens were absent from the training sentences in that fold. Hits use clipped overlap without requiring the same position. Test unique counts distinct predictions out of 50.')
    for m,z in t.items():
        row(m,[mean(z[f][k] for f in FOLDS) for k in ['bleu4','rouge_l','chrf++']]+
            [sum(z[f][k] for f in FOLDS) for k in ['exact','adjacent','new_words','matched_new_words']]+[z.get('test',{}).get('unique')])
    section('Length error in words',['Mean absolute error','Correct fraction','Within one','Replay error','Replay correct'])
    for mode in ['ridge','forest','mode']:
        row(mode,[mean(size[f][mode][m] for f in FOLDS) for m in ['mae','exact','within']]+[size['retro'][mode][m] for m in ['mae','exact']])
    section('Track 1 signer exclusions',['Clips','Isolated clips left','Sentence exclusion','Both sources'],
            'One seed and the same duration predictor throughout. The last row scores all 281 outputs together.')
    for g,z in strict1.items():
        row(g,[z['n'],z.get('isolated_count'),z['ordinary']['t1_score'],z['strict']['t1_score']])
    section('Word and character follow-up',['F0','F1','Mean','Outside vocabulary','Correct outside'],
            'The encoder and the predicted length stay fixed across these comparisons. Only seed 943 was used. Counts include both screen folds.')
    spelling = read('spelling.json')
    for m,z in spelling['mean'].items():
        results = [spelling['scores'][f][m] for f in FOLDS[:2]]
        row(m,[v['t1_score'] for v in results]+[z]+[sum(v[k] for v in results) for k in ('new','hits')])
    section('Length-matched translation swaps',['Eligible clips','Correct pairing','Mean swapped','97.5th percentile'],
            'The 500 random rotations preserve the predicted word count of each clip and exclude self matches. Singleton lengths are omitted.')
    for f,z in read('controls.json')['text'].items():
        row(f,[z['shuffle'][k] for k in ('n','actual','shuffled','high')])
    section('Track 2 recognition',columns+['Top 5 mean','Correct','Replay hits'],
            'Previous and blend omit the BiLSTM consistently. Complete includes it only where available. The first count covers 409 queries and the replay has 123.')
    for f in r:
        r[f].update(density[f])
    for m in r['fold0']:
        values = [r[f][m]['score'] if m in r[f] else None for f in FOLDS]
        rest = [None,None] if None in values else [mean(r[f][m]['top5'] for f in FOLDS),sum(r[f][m]['correct'] for f in FOLDS)]
        row(m,summary(values)+[r['retro'][m]['score']]+rest+[r['retro'][m]['correct']])
    section('Track 2 wrist visibility',['One wrist missing','Correct','Both seen','Correct','No matching visibility','Correct'],
            'One wrist missing means at least one wrist was absent throughout a clip. Both seen allows detections at different times. The final pair covers queries where no same-label reference shares this binary state.')
    for m in ['previous','new','blend','linear']:
        def count(k):
            return sum(r[f][m][k] for f in FOLDS)
        row(m,[count('one_hand'),count('one_right'),count('n')-count('one_hand'),count('two_right'),count('mismatch'),count('mismatch_right')])
    section('Track 2 unseen classes',columns[:5]+['Mean','Correct','Queries'],
            'Each held-out class supplies one reference after fitting. All 1,498 labels compete. Previous uses the four earlier novel-class models. The full ensemble has no equivalent on this split.')
    for m in novel['novel0']:
        values = [z[m]['score'] for z in novel.values()]
        row(m,values+[mean(values),sum(z[m]['correct'] for z in novel.values()),sum(z[m]['n'] for z in novel.values())])
    section('Track 2 signer exclusions',['Queries','Labels','Tuple hits','New hits','Average hits','Tuple score','New score','Average score'],
            'Only signs with another reference can be evaluated. Each signer has a different set of supported labels. Hits are additive, macro F1 is not.')
    keys = ['previous_tuple','new','average']
    for f,z in strict2.items():
        row(f,[z['n'],z['labels']]+[z['scores'][k][m] for m in ['correct','score'] for k in keys])
    row('Total',[sum(z['n'] for z in strict2.values()),None]+[sum(z['scores'][k]['correct'] for z in strict2.values()) for k in keys]+[None]*3)
    section('Reference-density correction on difficult splits',['Queries','Previous hits','Unscaled blend','Scaled alone','Scaled blend'],
            'The two rows use different controls. The class test uses the prior four-model ensemble. The signer test uses the prior tuple encoder alone.')
    stress = read('stress.json')
    for group, ref, combine in [('classes','previous','blend'),('signers','previous_tuple','average')]:
        source = novel if group=='classes' else {f:z['scores'] for f,z in strict2.items()}
        row(group,[sum(z[ref]['n'] for z in source.values())]+
            [sum(z[k]['correct'] for z in source.values()) for k in (ref,combine)]+
            [sum(z[k]['correct'] for z in stress[group].values()) for k in ('scaled','combined')])
    section('Joint metric',columns,'Each pair lists translation first and recognition second. Only the complete variants match the exported recognition systems on folds 0 and 1 and replay.')
    for m in a['scores']['fold0']:
        row(m,summary([a['scores'][f].get(m) for f in FOLDS])+[a['scores']['retro'][m]])
    section('Paired uncertainty',['T1 low','T1 high','T2 low','T2 high','Joint low','Joint high'],
            'Central 95% intervals from 2,000 within-fold paired clip resamples. T1 compares against previous. T2 compares the blend against previous for five and check, or complete for two and replay. Joint changes both tasks. If T2 stays fixed, divide both T1 endpoints by two for the joint change.')
    for name,z in paired['intervals'].items():
        for m in ['direct','blend','length_search','switch']:
            row(name+' · '+m,z[m]['translation']+z['recognition']+z[m]['combined'])
    section('Exploratory density adjustment',['T2 low','T2 high','Joint low','Joint high'],
            'Same draws as above, using the density-adjusted recognition blend and length search. This additional method was proposed after the original comparisons.')
    for name,z in paired['intervals'].items():
        row(name,z['scaled']+z['joint_scaled'])
    p = paired['scaled_accuracy']
    lines.extend(['',f"The density blend fixed {p['fixed']} errors and lost {p['lost']} correct labels. Its sign-clustered accuracy interval was {p['interval'][0]:+.5f} to {p['interval'][1]:+.5f}."])
    p = paired['paired_accuracy']
    lines.extend(['',f"Resampling {p['classes']} sign labels as clusters 5,000 times gave a 95% accuracy change interval from {p['interval'][0]:+.5f} to {p['interval'][1]:+.5f}. The unadjusted blend fixed {p['fixed']} errors and lost {p['lost']} correct labels. Intervals condition on the fitted models and exclude model-selection uncertainty.",''])
    path = OUT/'comparison.md'
    path.write_text('\n'.join(lines))
    LOG.add('tables', sha256=digest(path))


if __name__ == '__main__':
    report()
