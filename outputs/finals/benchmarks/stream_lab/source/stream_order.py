"""Test the dependence of the trained direct decoder on temporal order and clip content."""
import json
import numpy as np
import torch
from stream_model import SentenceModel,valid_mask
from stream_data import OUT,LOG,DATA,tables,digest,SPLITS
from aida_nsl.training.metrics import compute_track1_metrics


@torch.inference_mode()
def main():
    a,b,frame,splits,former = tables()
    data = np.load(OUT/'streams.npz')
    assert np.array_equal(data['ids'],frame.sequence_id.to_numpy(dtype=str))
    raw,n = torch.tensor(data['x']),torch.tensor(data['lengths'])
    rows = []
    for f in SPLITS:
        fit,val = splits[f]
        ref = a.iloc[val].phrase.tolist()
        lengths = n[val]
        time = torch.arange(raw.size(1))[None,:]
        valid = valid_mask(lengths,raw.size(1))
        rev = (lengths[:,None]-1-time).clamp_min(0)
        noise = torch.rand(valid.shape,generator=torch.Generator().manual_seed(7402))
        order = noise.masked_fill(~valid,2).argsort(1)
        for arm in ('all','shared','speed','all_speed'):
            path = OUT/f'{f}_{arm}_s42.pt'
            ck = torch.load(path,map_location='cpu',weights_only=False)
            assert np.array_equal(ck['valid'],val)
            model = SentenceModel(len(ck['words']))
            model.load_state_dict(ck['model'])
            x = ((raw[val]-ck['mean'])/ck['sd']).clamp(-5,5)*valid[:,:,None]
            ix = torch.arange(len(val))[:,None]
            row = dict(model=arm,split=f)
            for mode,values,lens in [('normal',x,lengths),('reversed',x[ix,rev]*valid[:,:,None],lengths),
                                    ('scrambled',x[ix,order],lengths),('wrong_clip',x.roll(1,0),lengths.roll(1,0))]:
                pred = model.generate(values,lens,ck['words'])
                if mode=='normal':
                    assert pred==json.loads(path.with_suffix('.json').read_text())
                row[mode] = compute_track1_metrics(pred,ref,data_dir=DATA)['t1_score']
            rows.append(row)
            LOG.add('order_check',seed=42,**row)
    result = {}
    for arm in ('all','shared','speed','all_speed'):
        result[arm] = {k:float(np.mean([r[k] for r in rows if r['model']==arm and r['split']!='retro']))
                       for k in ('normal','reversed','scrambled','wrong_clip')}
    path = OUT/'order.json'
    path.write_text(json.dumps(dict(means=result,rows=rows),indent=2))
    LOG.add('order_audit',sha256=digest(path))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
