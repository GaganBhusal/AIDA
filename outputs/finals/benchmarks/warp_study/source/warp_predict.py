"""Reevaluate completed checkpoints, reproducing the hold study input conditions."""
import time,sys
import torch,numpy as np
from hold_frames import D
from hold_predict import frame_compare
from pose_raw import OUT,LOG,digest,tables,suite
from pose_train import checkpoint,rec_parts,DEV
from pose_eval import predict,cases
from deep_rec import Dense

def evaluate(task,f,arm,seed,inputs,meta):
    result=predict(task,f,arm,seed,inputs,meta)
    if task=='T2':
        _,bank,val,y=rec_parts(meta,f)
        ck=torch.load(checkpoint(task,f,arm,seed),map_location=DEV,weights_only=False)
        net=Dense().to(DEV)
        net.load_state_dict(ck['model'])
        net.eval()
        result.update(frame_compare(net,ck,bank,val,y,inputs['clean'],
                        inputs if f!='test' else {'clean':inputs['clean']}))
        if f.startswith('novel'):
            assert set(y[result['train']]).isdisjoint(y[val])
    assert set(result['train']).isdisjoint(result['val'])
    assert all(np.isfinite(v).all() for v in result.values() if v.dtype.kind=='f')
    return result

def main(follow):
    assert OUT.name=='warp_study'
    meta={'T1':tables(),'T2':suite()}
    inputs={}
    for t in meta:
        with np.load(D/f'{t}_trim.npz') as z:
            inputs[t]={k:torch.tensor(z[k][:,0] if t=='T1' else z[k][...,:288],device=DEV) for k in ('clean','stress')}
    pending=[(t,f,arm,seed) for t in meta for f,seed in cases(t,'confirm') for arm in ('trim','warp')]
    last=time.monotonic()
    while pending:
        for spec in pending.copy():
            t,f,arm,seed=spec
            src=checkpoint(*spec)
            if not src.exists():continue
            dest=src.with_suffix('.npz')
            if not dest.exists():
                out=evaluate(*spec,inputs[t],meta[t])
                if f=='test':
                    replay=evaluate(*spec,inputs[t],meta[t])
                    for k,v in out.items():
                        if v.dtype.kind=='f':assert np.allclose(v,replay[k],atol=1e-5)
                        else:assert np.array_equal(v,replay[k])
                with dest.with_suffix('.part').open('wb') as h:np.savez(h,**out)
                dest.with_suffix('.part').replace(dest)
                LOG.add('predict',path=dest.name,source=digest(__file__),checkpoint=digest(src),sha256=digest(dest),verified=f=='test')
                print(dest.name,flush=True)
            pending.remove(spec);last=time.monotonic()
        if not follow:break
        if pending:
            if time.monotonic()-last>360:raise RuntimeError(f'Stalled: {pending[:2]}')
            time.sleep(6)
if __name__=='__main__':main('--follow' in sys.argv)
