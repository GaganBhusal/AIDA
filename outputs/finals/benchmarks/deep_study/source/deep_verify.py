"""Reload full-training checkpoints and verify saved scores and final files without training."""
import json
import numpy as np
import torch
from deep_data import OUT, LOG, data, digest, suite, tables
from deep_compare import read
from deep_rec import DEV, Dense, infer
from deep_text import SegmentTranslator


@torch.no_grad()
def verify():
    audit = read('audit.json')
    records = [json.loads(line) for line in (OUT/'events.jsonl').read_text().splitlines()]
    extra = [e for e in records if e['event']=='char_done']
    assert len(extra)==2
    for e in extra:
        p = OUT/'spelling'/(e['split']+'.pt')
        assert digest(p)==e['weight_hash'] and digest(p.with_suffix('.json'))==e['pred_hash']
        assert read('spelling.json')['scores'][e['split']]==e['metrics']
    assert len(list(OUT.rglob('*.pt')))==audit['verified']+len(extra)
    for item in audit['exports'].values():
        assert digest(OUT/item['path'])==item['sha256']
    t1,t2 = [read(k+'_selection.json') for k in ('T1','T2')]
    x = torch.tensor(data('T1')['x'],device=DEV)
    a,_,_,sp,_ = tables()
    s = suite()
    d = data('T2')
    views = [torch.tensor(d[k][:,:,:288],device=DEV) for k in ('x','motion')]
    result = {}
    for seed in t1['seeds']:
        p = OUT/f"T_test_{t1['model']}_{seed}.pt"
        ck = torch.load(p,map_location=DEV,weights_only=False)
        saved = np.load(p.with_suffix('.npz'))
        net = SegmentTranslator(len(ck['words']),t1['model']=='adaptive').to(DEV)
        net.load_state_dict(ck['state'])
        net.eval()
        assert np.array_equal(ck['fit'],np.arange(len(a))) and np.array_equal(ck['val'],sp['test'][1])
        assert np.array_equal(ck['words'],saved['words'])
        h,c = net.encode(((x[len(a):]-ck['mu'])/ck['sd']).clamp(-5,5))
        top1 = saved['token'][:,:,:,0]
        logits = saved['logits']
        error = 0.
        for n in range(2,12):
            pred = net.decode(h,c,torch.full((len(h),),n,device=DEV))
            scores = pred.topk(12,dim=2)
            assert np.array_equal(scores.indices[:,:n,0].cpu().numpy(),top1[:,n-2,:n])
            diff = np.abs(scores.values.cpu().numpy()-logits[:,n-2])
            print("T1",seed,n,"all",diff.max(),"active",diff[:,:n].max(),flush=True)
            error = max(error,float(diff[:,:n].max()))
        assert error < .001
        result['T1_'+str(seed)] = error
    for seed in t2['seeds']:
        p = OUT/f"R_test_{t2['model']}_{seed}.pt"
        ck = torch.load(p,map_location=DEV,weights_only=False)
        net = Dense().to(DEV)
        net.load_state_dict(ck['model'])
        x,y = [((v-ck['mu'])/ck['sd']).clamp(-5,5) for v in views]
        bank,val = s.splits['test']
        assert np.array_equal(ck['train'],bank) and np.array_equal(ck['val'],val)
        score,_ = infer(net,x,y,bank,val,s.labels)
        saved = np.load(p.with_suffix('.npz'))['scores']
        assert np.array_equal(score.argmax(1),saved.argmax(1))
        error = float(np.max(abs(score-saved)))
        assert error < .005
        result['T2_'+str(seed)] = error
    report = dict(main=audit['verified'],additional=len(extra),total=audit['verified']+len(extra),
                  device=DEV, max_abs_error=result, exports=len(audit['exports']),
                  steps=sum(audit['updates'].values())+sum(e['steps'] for e in records if e['event']=='char_start'))
    p = OUT/'verified.json'
    p.write_text(json.dumps(report,indent=2))
    LOG.add('reloaded',sha256=digest(p),source=digest(__file__),**report)
    print(report)


if __name__=='__main__':
    verify()
