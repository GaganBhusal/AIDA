"""Publish fold-level tables from completed local audits."""
from statistics import mean
import json
from transfer_data import OUT,log,digest
def read(name):return json.loads((OUT/name).read_text())
def main():
    a=read('audit.json');rec=read('recognition_3.json');paths=read('paths.json')
    text=read('translation.json');gen=read('generation.json')['scores']
    folds=['fold'+str(i) for i in range(5)]
    lines=['# Detailed experiment tables','','The official metric rewards higher scores. Each fold has equal weight in the mean. Replay overlaps the random folds. A dash marks an untested condition. See [methods and sources](METHODS.md) for recipe definitions.','']
    def section(title,columns):
        lines.extend(['## '+title,'','| Model | '+' | '.join(columns)+' |','|---|'+'---:|'*len(columns)])
    def row(k,values):
        lines.append('| '+k+' | '+' | '.join('—' if v is None else str(v) if isinstance(v,int) else f'{v:.5f}' for v in values)+' |')
    base=['F0','F1','F2','F3','F4','Mean','Replay']
    section('Track 1 · generation and sentence selection',base+['Signer','New sentences on test'])
    for k,r in sorted({**gen,**text,**paths}.items(),key=lambda v:-v[1]['mean']):
        row(k,[r[f]['t1_score'] for f in folds]+[r['mean'],r['retro']['t1_score'],r.get('group',{}).get('t1_score'),r['test']['novel']])
    lines+=['','Signer scores pool predictions from five group splits. New sentences counts outputs absent from the complete training library. The test set has 50 translation requests.','']
    section('Track 1 · word recovery over 281 held-out sentences',['New sentences','Exact','Adjacent repeats','Unseen words emitted','Correct unseen words'])
    for k,r in paths.items():
        row(k,[sum(r[f][m] for f in folds) for m in ('novel','exact','adjacent','new_words','matched_new_words')])
    lines+=['','Unseen words are absent from that fold’s sentence training text. A correct word is counted by clipped token overlap, irrespective of its position.','']
    section('Track 2 · recognition',base+['Five-fold top 5','Replay correct / 123'])
    for k,r in {**rec,**a['mouth']}.items():
        row(k,[r[f]['score'] for f in folds]+[mean(r[f]['score'] for f in folds),r['retro']['score'],mean(r[f]['top5'] for f in folds),r['retro']['correct']])
    lines+=['','The common baseline omits BiLSTM everywhere. The previous baseline includes it on folds 0 and 1, replay and test. Its five-fold mean therefore describes a mix of two configurations.','']
    section('Track 2 · recognition of classes excluded during encoder training',base[:-1]+['Correct / 239'])
    for k,r in read('unseen.json').items():
        row(k,[v['score'] for v in r.values()]+[mean(v['score'] for v in r.values()),sum(v['correct'] for v in r.values())])
    lines+=['','Each query class supplies one example only after encoder fitting. All 1,498 classes compete. The same 170 repeated labels occur in the ordinary folds too.','']
    section('Both tasks · equal task weights',base+['F0–1 mean'])
    for k,r in a['scores'].items():
        scores=[(r[f]['t1']+r[f]['t2'])/2 for f in folds]
        row(k,scores+[mean(scores),(r['retro']['t1']+r['retro']['t2'])/2,mean(scores[:2])])
    lines+=['','For the full model compare the first two folds and replay. For a consistent five-fold test compare control with matched.','']
    section('Paired bootstrap intervals for score changes',['Lower','Upper'])
    for k,values in a['intervals'].items():row(k,values)
    lines+=['','Five uses common recognition on both sides. Two and retro use the available full baseline. These are 2.5th and 97.5th percentiles from 2,000 paired draws. Clip resampling conditions on trained models, ignores signer and class clusters and does not correct for selecting among many experiments.','']
    dest=OUT/'comparison.md'
    dest.write_text('\n'.join(lines))
    log.add('tables',sha256=digest(dest))
if __name__=='__main__':main()
