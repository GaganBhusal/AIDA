"""Freeze the two-fold decision before computing any new held-out prediction."""
import json,sys
from statistics import mean
from datetime import datetime,timezone
from deep_data import OUT,LOG,digest
def lock(task):
    modes={'T1':['fixed','variable','adaptive'],'T2':['dense','memory','restore']}[task]
    steps={'T1':1350,'T2':1500}[task]
    key='score' if task=='T2' else 't1_score'
    events=[json.loads(s) for s in (OUT/'events.jsonl').read_text().splitlines()]
    relevant=[r for r in events if r.get('track')==task and r.get('seed')==943 and r.get('step')==steps and r['event']=='curve']
    scores={mode:mean(next(r[key] for r in relevant if r['model']==mode and r['split']==f) for f in ('fold0','fold1')) for mode in modes}
    winner=max(scores,key=scores.get)
    path=OUT/f'{task}_selection.json'
    if path.exists():
        assert json.loads(path.read_text())['model']==winner
    else:
        assert not any(r['event']=='fit' and r['track']==task and r['split'] not in ('fold0','fold1') for r in events)
        record=dict(model=winner,means=scores,time=datetime.now(timezone.utc).isoformat(),protocol=digest(OUT/'PROTOCOL.md'),
                   seeds=[943,287],fixed_step=steps)
        path.write_text(json.dumps(record,indent=2))
    if not any(r['event']=='locked' and r['track']==task for r in events):
        LOG.add('locked',track=task,decision=json.loads(path.read_text()))
    print(winner)
if __name__=='__main__':lock(sys.argv[1])
