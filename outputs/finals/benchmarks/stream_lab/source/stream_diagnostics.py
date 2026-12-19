"""How much of each prediction is a genuinely new combination of training words?"""
from collections import Counter
import json
import numpy as np
import torch
from stream_data import DATA,OUT,LOG,norm,tables,dictionary,digest
from stream_evaluate import FOLDS,GROUPS,read,compute_track1_metrics


def run():
    a,b,frame,splits,former = tables()
    events = [json.loads(line) for line in (OUT/'events.jsonl').read_text().splitlines()]
    files = {e['path']:e for e in events if e['event']=='trained'}
    banks = {e['sha256'] for e in events if e['event']=='pretrained'}
    fit_checks = 0
    pre_checks = 0
    for f,(fit,valid) in splits.items():
        available = former if f=='retro' else np.arange(len(b))
        exact,shared,stats = dictionary(a.iloc[fit].phrase,b.iloc[available].sign)
        vocab = set(' '.join(a.iloc[fit].phrase.map(norm)).split())
        for path in OUT.glob(f'{f}_pre_*.pt'):
            state = torch.load(path,weights_only=False,map_location='cpu')
            assert digest(path) in banks
            bank = state['bank']-len(a)
            mode = path.stem.split('_')[2]
            if mode=='matched':
                assert len(bank)==len(set(bank))==int(exact.sum()) and set(bank)<=set(available[~exact])
                assert Counter(Counter(b.iloc[bank].sign).values())==Counter(Counter(b.iloc[available[exact]].sign).values())
            else:
                assert np.array_equal(bank,available[exact] if mode=='shared' else available)
            pre_checks += 1
        for path in OUT.glob(f'{f}_*_s[0-9]*.pt'):
            assert digest(path)==files[str(path)]['sha256']
            ck = torch.load(path,weights_only=False,map_location='cpu')
            assert np.array_equal(ck['fit'],fit) and np.array_equal(ck['valid'],valid)
            assert set(ck['words'][4:])==vocab and ck['steps']==420
            fit_checks += 1
    assert fit_checks==len(files)
    results = dict(verified_translators=fit_checks,verified_pretrains=pre_checks,labels=b.sign.nunique(),splits={})
    for name,folds in [('pooled',FOLDS),('replay',['retro']),('group',GROUPS),('test',['test'])]:
        refs,seen,oov,libs,transferable = [],[],[],[],[]
        isolated = set((b.iloc[former] if name=='replay' else b).sign.map(norm))
        for f in folds:
            fit,val = splits[f]
            lib = set(a.iloc[fit].phrase.map(norm))
            words = set(' '.join(lib).split())
            libs.extend([lib]*len(val))
            if f!='test':
                for ref in a.iloc[val].phrase.map(norm):
                    refs.append(ref)
                    seen.append(ref in lib)
                    oov.append(sum(w not in words for w in ref.split()))
                    transferable.append(sum(w not in words and w in isolated for w in ref.split()))
        detail = dict(n=len(libs),models={})
        if refs:
            detail.update(known_sentences=sum(seen),unseen_words=sum(oov),unseen_sentences=sum(x>0 for x in oov),
                          words=sum(len(s.split()) for s in refs),unseen_with_isolated_label=sum(transferable),
                          fully_covered_with_isolated=sum(u==v for u,v in zip(oov,transferable)))
        for model,rank in [('all',False),('shared',False),('speed',False),('all_speed',False),
                           ('shared',True),('consensus',True),('Agreement',False),('elastic',False)]:
            pred = [norm(p) for f in folds for p in read(f,model,42,rank)]
            assert len(pred)==len(libs)
            novel = [p not in lib for p,lib in zip(pred,libs)]
            row = dict(novel=sum(novel),mean_words=np.mean([len(p.split()) for p in pred]),unique=len(set(pred)))
            if refs:
                row.update(exact=sum(p==r for p,r in zip(pred,refs)),**compute_track1_metrics(pred,refs,data_dir=DATA))
                for k,keep in [('in_vocab',[i==0 for i in oov]),('has_oov',[i>0 for i in oov])]:
                    use = [i for i,ok in enumerate(keep) if ok]
                    if use:
                        row[k] = compute_track1_metrics([pred[i] for i in use],[refs[i] for i in use],data_dir=DATA)
            detail['models'][('rank_' if rank else '')+model] = row
        results['splits'][name] = detail
    path = OUT/'diagnostics.json'
    path.write_text(json.dumps(results,indent=2))
    LOG.add('diagnostics',sha256=digest(path),fits=fit_checks,pretrains=pre_checks)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    run()
