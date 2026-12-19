"""Compare answers after recomputing both new neural components on the CPU."""
import json
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import deep_decode
from deep_compare import read, recognition
from deep_data import OUT, LOG, DATA, digest, suite, data, tables, load_aida_tables
from deep_density import calibrated
from deep_rec import Dense
from deep_text import SegmentTranslator


@torch.no_grad()
def run():
    a,_,_,sp,_ = tables()
    _,_,_,mapping = load_aida_tables(DATA)
    inv = {v:k for k,v in mapping.items()}
    fit,val = sp['test']
    parts = deep_decode.load_predictions('test',fit,val,True)
    cfg = read('T1_selection.json')
    t = data('T1')
    x = torch.tensor(t['x'][len(a):])
    errors = {}
    top_changes = {}
    for seed,part in zip(cfg['seeds'],parts[0]):
        ck = torch.load(OUT/f"T_test_{cfg['model']}_{seed}.pt",map_location='cpu',weights_only=False)
        net = SegmentTranslator(len(ck['words']),cfg['model']=='adaptive').eval()
        net.load_state_dict(ck['state'])
        h,c = net.encode(((x-ck['mu'])/ck['sd']).clamp(-5,5))
        keys = [net.decode(h,c,torch.full((len(x),),k)).topk(12,dim=2) for k in range(2,12)]
        ix = torch.stack([s.indices for s in keys],1).numpy()
        raw = torch.stack([s.values for s in keys],1).numpy()
        errors['T1_'+str(seed)] = float(abs(raw-part['logits']).max())
        top_changes[str(seed)] = sum(int(np.sum(ix[:,k-2,:k,0]!=part['token'][:,k-2,:k,0])) for k in range(2,12))
        part.update(token=ix,logits=raw)
    with patch.object(deep_decode,'load_predictions',return_value=parts):
        new = deep_decode.decode('test',fit,val,a)
    s = suite()
    cfg = read('T2_selection.json')
    db = data('T2')
    views = [torch.tensor(db[k][:,:,:288]) for k in ['x','motion']]
    bank,query = s.splits['test']
    base = recognition(s,'test')
    pairs = []
    for seed in cfg['seeds']:
        ck = torch.load(OUT/f"R_test_{cfg['model']}_{seed}.pt",map_location='cpu',weights_only=False)
        net = Dense().eval()
        net.load_state_dict(ck['model'])
        pair = np.mean([calibrated(net,((v-ck['mu'])/ck['sd']).clamp(-5,5),bank,query,s.labels) for v in views],0)
        errors['T2_'+str(seed)] = float(abs(pair[0]-base['seed'+str(seed)]).max())
        pairs.append(pair)
    unscaled,scaled = np.mean(pairs,0)
    base.update(complete_blend=.5*(base['complete']+unscaled),complete_scaled=.5*(base['complete']+scaled))
    changes = {}
    for k,item in read('audit.json')['exports'].items():
        df = pd.read_csv(OUT/item['path'],dtype=str,keep_default_na=False)
        mask = df.task_type.eq('translation')
        signs = [inv[i] for i in base[item['recognition']].argmax(1)]
        changes[k] = dict(translation=int((df.loc[mask,'prediction']!=new[item['translation']]).sum()),
                          recognition=int((df.loc[~mask,'prediction']!=signs).sum()))
    result = dict(max_absolute_difference=errors,changed_top_words=top_changes,changed_export_rows=changes)
    dest = OUT/'portability.json'
    dest.write_text(json.dumps(result,indent=2))
    LOG.add('cpu_replay',sha256=digest(dest),source=digest(__file__),**result)
    print(result)


if __name__=='__main__':
    run()
