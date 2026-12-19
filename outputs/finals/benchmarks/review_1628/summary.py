"""Reconcile the seven rounds from 16:28 NPT. Data and existing studies stay unchanged."""
import json,hashlib,csv,statistics as st
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
d=Path(__file__).resolve().parent
r=d.parent
dirs=['../alignment','dec18','translation_lab','stream_lab','transfer_lab','deep_study','pose_study']
folds=['fold'+str(i) for i in range(5)]
fs=folds+['retro']
read=lambda file:json.loads(file.read_text())
def scores(group):
    return {(z['model'],z['split']):z['score'] for z in map(json.loads,(r/group/'events.jsonl').read_text().splitlines()) if z['event']=='score'}
def csvread(path):
    with path.open() as fd:return list(csv.reader(fd))
sample=csvread(r.parent/'data/final-public/sample_submission.csv')
official={f for dirname in dirs for f in (r/dirname).glob('submission*.csv')}
catalog={}
def add(folder,name,screen,replay,allfolds=None,shift=None,shift_replay=None,sha=None,t2=False):
    file=r/folder/name
    assert file in official
    data=csvread(file)
    assert data[0]==sample[0] and len(data)==175 and all(v[:2]==u[:2] and len(v)==3 and v[2].strip() for v,u in zip(data,sample))
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    if sha:assert digest==sha,name
    assert file.stem not in catalog
    catalog[file.stem]=dict(file=str(file.relative_to(r)),sha256=digest,scope='recognition' if t2 else 'both',
        screening=screen,replay=replay,folds=allfolds,mean=st.mean(allfolds) if allfolds else None,
        worst=min(allfolds) if allfolds else None,later=st.mean(allfolds[2:]) if allfolds else None,
        shift=shift,shift_replay=shift_replay)
def mean(z):return st.mean(z)
for file,source,recipe in [('anatomy','validation','fused'),('temporal','temporal_validation','balanced'),('reranked','rerank_validation','blend'),('dual','dual_validation','three_way')]:
    z=read(r.parent/'alignment'/(source+'.json'))
    assert all(recipe in z[f] for f in ['fold0','fold1','retro'])
    add('../alignment','submission_'+file+'.csv',mean(z[f][recipe]['score'] for f in fs[:2]),z['retro'][recipe]['score'],t2=True)
for x in read(r/'dec18/manifest.json'):
    add('dec18',x['file'],x['mean01'],x['retro'],sha=x['sha256'],t2=True)
t=read(r/'translation_lab/audit.json')
s=scores('translation_lab')
for k,e in t['test'].items():
    if k=='recognition_only':
        add('translation_lab',e['file'],mean(s[e['recognition'],f] for f in folds[:2]),s[e['recognition'],'retro'],sha=e['sha256'],t2=True)
        continue
    ff=[(s[e['translation'],f]+s[e['recognition'].replace('dual','verifiers'),f])/2 for f in folds]
    add('translation_lab',e['file'],mean(t[f][k]['final'] for f in folds[:2]),t['retro'][k]['final'],ff,sha=e['sha256'])
stream=read(r/'stream_lab/audit.json')
for tag,arm,rank in [('stream','consensus',True),('filtered','restricted',True),('full_vocab','unrestricted',True),
                            ('shared_rank','shared',True),('speed','speed',False),('all_speed','all_speed',False),
                            ('free','all',False),('free_filtered','shared',False),('free_weighted','weighted',False)]:
    e=stream['exports'][tag]
    z,=[m for m in stream['scores'] if m['model']==arm and m['seed']==42 and m['family']==('reranked' if rank else 'direct')]
    joint=lambda f,mode:(z[f]+s['regional s42 + TCN + '+mode,f])/2
    add('stream_lab',e['file'],mean(joint(f,'dual') for f in folds[:2]),joint('retro','dual'),[joint(f,'verifiers') for f in folds],sha=e['sha256'])
tr=read(r/'transfer_lab/audit.json')
deep=read(r/'deep_study/audit.json')
for k,e in tr['exports'].items():
    z=tr['scores'][k]
    ff=[deep['scores'][f][{'ordered':'previous+previous','switch':'previous_switch+previous'}[k]] if k!='translation' else (z[f]['t1']+tr['scores']['control'][f]['t2'])/2 for f in folds]
    add('transfer_lab',e['path'],mean(z[f]['final'] for f in folds[:2]),z['retro']['final'],ff,sha=e['sha256'])
p=read(r/'pose_study/paired.json')['summary']
extra=read(d/'extra.json')
for k,e in deep['exports'].items():
    key=e['translation']+'+'+e['recognition']
    z=deep['scores']
    matched=e['translation']+'+'+dict(complete='previous',complete_blend='blend',complete_scaled='previous_scaled')[e['recognition']]
    add('deep_study',e['path'],mean(z[f][key] for f in folds[:2]),z['retro'][key],[z[f][matched] for f in folds],
        p['five']['scores']['density_damaged']['final'] if k=='density' else mean(extra[f][k+'2damaged'] for f in folds) if k in ('joint','length') else None,p['replay']['scores']['complete_damaged']['final'] if k=='density' else extra['retro'][k+'3damaged'] if k in ('joint','length') else None,sha=e['sha256'])
clean=read(d/'clean.json')['folds']
for k,e in read(r/'pose_study/audit.json')['files'].items():
    same={'geometry':'core_geometry','fusion':'core'}.get(k,k)
    shifted={'core':'density_fused','geometry':'density_fixed','fusion':'density_fused','mixed':'blend_stress','aligned':'corrected_stress','retrained':'trained_stress','ensemble':'ensemble_stress'}[k]
    shreplay={'geometry':'complete_fixed','fusion':'complete_fused'}.get(k,shifted)
    add('pose_study',e['path'],mean(clean[f][k]['final'] for f in folds[:2]),clean['retro'][k]['final'],[clean[f][same]['final'] for f in folds],p['five']['scores'][shifted]['final'],p['replay']['scores'][shreplay]['final'],sha=e['sha256'])
assert {r/x['file'] for x in catalog.values()}==official
(d/'inventory.json').write_text(json.dumps(catalog,indent=2))
fmt=lambda n:'—' if n is None else f'{n:.5f}'
lines=['# Finals model comparison · 18 December from 4:28 pm Kathmandu time','',
'All 40 local exports passed the 174-row ID and task-order check. The 11 files with only recognition results are compared separately. The remaining 29 have both scores. Every score below is local. No upload or tuning on leaderboard results occurred in this review.','',
'## How to read the columns','',
'The five-fold means, worst folds, later folds (2–4) and shifted five-fold means consistently exclude the historical BiLSTM. Its checkpoints cover only folds 0 and 1 and replay. The screening and replay columns use the actual exported recipe, including the BiLSTM when present. Core and Fusion therefore share a five-fold proxy. Pose Geometry uses its corresponding proxy. Folds 0 and 1 informed selection. Replay uses the former semifinal test clips now labeled in finals and partially overlaps the folds. A dash means that combination was unavailable.','',
'The camera test perturbs held-out inputs only. The original labeled clips provide the clean scores. A fold minimum is descriptive and can be noisy. No score combines clean and shifted performance into a single arbitrary ranking.','',
'## Both tasks, ordered by clean five-fold mean','',
'| Candidate | Clean mean | Worst fold | Folds 2–4 | Screen | Replay | Shifted mean | Shifted replay |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
def link(k,v):return '['+k.removeprefix('submission_')+'](../'+v['file']+')'
for k,v in sorted(catalog.items(),key=lambda p:-(p[1]['mean'] or 0)):
    if v['scope']=='both':
        lines.append('| '+link(k,v)+' | '+' | '.join(fmt(v[t]) for t in ('mean','worst','later','screening','replay','shift','shift_replay'))+' |')
lines+=['','## Track 2 only, ordered by replay','','These files retain an older translator without matching replay scores. Their recognition scores cannot be ranked against combined scores.','','| Candidate | Screen | Replay |','|---|---:|---:|']
for k,v in sorted(catalog.items(),key=lambda p:-p[1]['replay']):
    if v['scope']=='recognition':lines.append('| '+link(k,v)+' | '+fmt(v['screening'])+' | '+fmt(v['replay'])+' |')
lines+=['','## Source records','','| Group | Local export times | Files | Record |','|---|---|---:|---|']
for dirname in dirs:
    files=sorted(f.stat().st_mtime for f in (r/dirname).glob('submission*.csv'))
    stamps=[datetime.fromtimestamp(t,ZoneInfo('Asia/Kathmandu')) for t in files]
    assert min(stamps)>=datetime.fromisoformat('2026-12-18T16:28:00+05:45')
    lines.append('| '+dirname.split('/')[-1]+' | '+stamps[0].strftime('%H:%M')+'–'+stamps[-1].strftime('%H:%M')+' | '+str(len(files))+' | [Results](../'+dirname+('/dual_validation.json' if dirname=='../alignment' else '/comparison.md')+') |')
lines+=['','[All hashes and fold scores](inventory.json) · [Clean input comparison](clean.json) · [Robustness tests](../pose_study/comparison.md) · [Earlier signer and class checks](../deep_study/comparison.md)','',
'For this review the missing clean-aligned comparison was reconstructed from the fixed networks and the same historical classifier recipes on the same folds. Each hand-shape and temporal classifier was refitted on its original training pairs. All seven final pose exports were reproduced. See [the evaluation script](compare.py), [the verifier replay](check_clean.py) and [additional camera checks for Joint and Length](extra.py).']
lines[3:3]=[
'## Which result matters most?',
'',
'**First choice — [Pose Core](../pose_study/submission_pose_core.csv).** Density had the highest clean mean. Core finished 0.00099 behind, won three of the five clean folds and led on folds 2–4. The paired 95% interval for Core minus Density was −0.00525 to +0.00344 over 2,000 within-fold clip resamples. The clean winner is uncertain. Under the simulated camera changes, Core scored 0.19938 against 0.06884 for Density. The [measured wrist discrepancy](../pose_study/EVIDENCE.md) in the real test clips makes this shift relevant, although a simulation cannot predict the public score.',
'',
'**Best replay — [Pose Retrained](../pose_study/submission_pose_retrained.csv).** It scored 0.19108 on the former semifinal examples and 0.19283 when those examples were shifted. It also had the highest minimum across the four aggregate conditions (clean and shifted five-fold means, clean and shifted replay) among the ten exports with all four measurements. The five-fold minimum in the table measures a different question. Pose Ensemble had the strongest single worst clean fold at 0.17754.',
'',
'**Signer and vocabulary limits.** The translation blend in the earlier deep study led its sentence-only signer check at 0.07476. A stricter check also removed the person from the isolated dictionary. There the retrained translation network scored 0.05534 and the aligned blend 0.05522. On the separate recognition checks the pose blend got 65 of 233 supported queries from excluded signers right and the retrained recognizer got 63. On held-out classes with one example supplied after training, they got 40 and 39 of 239. The earlier unscaled recognition blend got 45 of 239. These are component tests with different training controls. They cannot rank entire CSVs on unseen signers or vocabulary.',
'',
'**Comparison limits.** The camera test covers ten of the 29 combined files. Ordinary recognition validation can directly score only repeated labels. Only 170 of 1,498 label classes have repeats. The counts above describe specific checks with overlapping data. We did not train new neural networks or submit any files.',
'']
(d/'comparison.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
