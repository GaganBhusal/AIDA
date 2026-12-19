"""Independent query crop check and controlled DTW vs synchronized frame distances."""
import torch,numpy as np
from torch.nn.functional import normalize
from hold_frames import P,D
import pose_eval as ev
from pose_raw import tables,suite,FOLDS
from pose_train import DEV,rec_parts
from deep_rec import Dense
from score_finals_alignment import relative

def distance(cost,band=4):
    t=cost.shape[0]
    assert t==cost.shape[1]
    inf=torch.full_like(cost[0,0],torch.inf)
    prev=[torch.zeros_like(inf)]+[inf]*t
    for i in range(t):
        row=[inf]*(t+1)
        for j in range(max(i-band,0),min(t,i+band+1)):
            v=cost[i,j]
            row[j+1]=v+torch.minimum(prev[j]+v,torch.minimum(prev[j+1],row[j]))
        prev=row
    return torch.stack([cost.diagonal(dim1=0,dim2=1).mean(-1),prev[-1]/(2*t)])

@torch.no_grad()
def frame_compare(net,ck,bank,val,labels,clips,queries):
    def encode(x):
        x=((x-ck['mu'])/ck['sd']).clamp(-5,5)
        return normalize(torch.cat([net(u)[2] for u in x.split(192)]).reshape(len(x),16,3,128).mean(2),dim=-1)
    ref=encode(clips[bank,0])
    q=encode(torch.cat([x[val,0] for x in queries.values()]))
    result=[]
    for z in q.split(20):
        c=(1-(z.flatten(0,1)@ref.flatten(0,1).T)).clamp_min(0)
        result.append(distance(c.reshape(len(z),16,len(ref),16).permute(1,3,0,2).contiguous()).cpu().numpy())
    ans={}
    for k,block in zip(queries,np.split(np.concatenate(result,1),len(queries),axis=1)):
        for kind,z in zip(['sync','dtw'],block):
            out=np.full((labels[bank].max()+1,len(val)),-np.inf,dtype='f')
            np.maximum.at(out,labels[bank],-z.T)
            assert np.isfinite(out).all()
            ans[k+'_'+kind]=relative(out.T)
    return ans

def run(task):
    arm='level' if task=='T1' else 'jitter'
    meta=tables() if task=='T1' else suite()
    raw=np.load(P/f'{task}_level.npz')
    tr=np.load(D/f'{task}_trim.npz')
    assert np.array_equal(raw['ids'],tr['ids'])
    def load(a,k):
        x=a[k]
        return torch.tensor(x[:,0] if task=='T1' else x[...,:288],device=DEV)
    q={'clean':load(raw,'clean'),'trim':load(tr,'clean'),'stress':load(raw,'stress'),'trimstress':load(tr,'stress')}
    extra=['strict'+str(i) for i in range(5 if task=='T1' else 4)]
    if task=='T2':extra+=['novel'+str(i) for i in range(5)]
    for f in FOLDS+['retro','test']+extra:
        dest=D/f'{task}_{f}.npz'
        if dest.exists():continue
        out={}
        for seed in ((943,) if f in extra else (943,287)):
            path=P/f'{task}_{f}_{arm}_{seed}.pt'
            ev.source=lambda *args:path
            inp=q if f!='test' else {'clean':q['trim'].clone()}
            if task=='T2' and f=='test':inp['clean'][:len(meta.train)]=q['clean'][:len(meta.train)]
            pred=ev.predict(task,f,arm,seed,inp,meta)
            old=np.load(path.with_suffix('.npz'))
            assert np.array_equal(old['val'],pred['val'])
            if f!='test':
                key='clean' if task=='T2' else 'clean_logits'
                assert np.allclose(pred[key],old[key],atol=0.001)
            for k,z in pred.items():
                if k.startswith('trim') or (f=='test' and k.startswith('clean')):
                    out[str(seed)+'_'+k.replace('clean','trim')]=z
            if task=='T2':
                _,bank,val,y=rec_parts(meta,f)
                ck=torch.load(path,map_location=DEV,weights_only=False)
                net=Dense().to(DEV)
                net.load_state_dict(ck['model']);net.eval()
                for k,z in frame_compare(net,ck,bank,val,y,q['clean'],q if f!='test' else {k:q[k] for k in ('clean','trim')}).items():
                    out[k]=out.get(k,0)+(1. if f in extra else .5)*z
        np.savez(dest,val=pred['val'],**out)
        print(task,f,flush=True)
if __name__=='__main__':
    print(DEV)
    for task in ['T1','T2']:run(task)
