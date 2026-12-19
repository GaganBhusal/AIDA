"""Transfer isolated-sign encoders to sentence retrieval through local temporal windows."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

from finals_encoder_sweep import Encoder
from sign_lab import OUT,PRIOR,DATA,log,stage,dataset,t1_splits,evaluate_t1,digest,load_official_metric_module


@torch.inference_mode()
def contextual(raw,prefix,arch):
    state = torch.load(PRIOR/f'{prefix}_{arch}_all.pt',map_location='cpu',weights_only=False)
    assert len(state['bank'])==(1614 if prefix=='retro' else 1737)
    model = Encoder(arch,361)
    model.load_state_dict(state['model'])
    model.eval()
    x = ((torch.from_numpy(raw[:,:,:361])-state['mean'])/state['sd']).clamp(-5,5)
    banks = []
    for length in (10,20,36):
        starts = torch.linspace(0,x.size(1)-length,12).round().long()
        clips = x[:,starts[:,None]+torch.arange(length)].reshape(-1,length,361)
        clips = F.interpolate(clips.transpose(1,2),size=20,mode='linear',align_corners=True).transpose(1,2)
        z = torch.cat([model(chunk) for chunk in clips.split(256)])
        banks.append(z.reshape(len(raw),12,-1).numpy())
    return banks


def aligned(z):
    n,t,c = z.shape
    a = z.reshape(-1,c)
    sim = (a@a.T).reshape(n,t,n,t).transpose(0,2,1,3)
    diag = np.diagonal(sim,axis1=2,axis2=3)
    hit = sim.max(-1)
    best = np.sort(hit,axis=-1)
    parts = [hit.mean(-1),best[:,:,-3:].mean(-1),best[:,:,0],diag.mean(-1),diag.std(-1)]
    for i,j in ((0,4),(4,8),(8,12)):
        block = sim[:,:,i:j,i:j]
        parts.extend([block.max(-1).mean(-1),block.max((2,3)),hit[:,:,i:j].mean(-1)])
    return np.stack(parts+[p.T for p in parts],axis=-1)


def targets(sentences):
    values = np.zeros((len(sentences),len(sentences)))
    for mode,ns,w in [('char',(2,5),.45),('word',(1,2),.55)]:
        vec = TfidfVectorizer(analyzer=mode,ngram_range=ns,tokenizer=str.split if mode=='word' else None,
                             token_pattern=None,lowercase=False,sublinear_tf=True)
        features = vec.fit_transform(sentences)
        values += (features@features.T).toarray()*w
    return values


def score_pairs(x,fit,valid,labels,mode,f):
    a,b = np.where(~np.eye(len(fit),dtype=bool))
    model = HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=10,min_samples_leaf=30,
                  learning_rate=.07,l2_regularization=2.,early_stopping=False,random_state=42)
    y = labels[a,b]
    log.add('fit',model=mode,track='T1',split=f,trees=100,n_train=len(a),seed=42,features=x.shape[-1])
    model.fit(x[fit[a],fit[b]],y,sample_weight=1+6*y)
    s = model.predict(x[valid[:,None],fit].reshape(-1,x.shape[-1])).reshape(len(valid),-1)
    np.savez(OUT/f'{f}_{mode}.npz',scores=s,fit=fit,valid=valid)
    log.add('trained',model=mode,track='T1',split=f)
    return s


def language_overlap(train,fit,metric,cache):
    sentences = train.phrase.to_numpy()
    result = np.zeros((len(fit),len(fit)),dtype='f')
    for i,left in enumerate(fit):
        for j,right in enumerate(fit):
            if i==j:
                continue
            key = int(left),int(right)
            if key not in cache:
                a,b = sentences[left],sentences[right]
                cache[key] = .55*metric._rouge_l(a,b)+.45*metric._chrf_plus_plus(a,b)
            result[i,j] = cache[key]
    return result


def main():
    train,test,raw = dataset('T1')
    metric = load_official_metric_module(DATA)
    splits = t1_splits(train)
    splits['test'] = np.arange(len(train)),np.arange(len(train),len(raw))
    basic = np.load(OUT/'phrase_distances.npy',mmap_mode='r')
    cache = {}
    for prefix in ('test','retro'):
        file = OUT/f'{prefix}_local_signs.npy'
        if not file.exists():
            extra = [aligned(z) for arch in ('BiGRU','DilatedTCN') for z in contextual(raw,prefix,arch)]
            np.save(file,np.concatenate(extra,axis=2))
            del extra
        local = np.load(file,mmap_mode='r')
        full = np.concatenate([basic,local],axis=2)
        for f,(fit,valid) in splits.items():
            if (prefix=='retro')!=(f=='retro'):
                continue
            bank = train.iloc[fit].phrase.to_numpy()
            lex = targets(bank)
            overlap = language_overlap(train,fit,metric,cache)
            source = np.load(OUT/f'{f}_retrieval.npz')
            assert np.array_equal(source['fit'],fit) and np.array_equal(source['valid'],valid)
            a = score_pairs(full,fit,valid,lex,'SegmentTFIDF',f)
            b = score_pairs(full,fit,valid,overlap,'SegmentOverlap',f)
            c = score_pairs(basic,fit,valid,overlap,'AnatomyOverlap',f)
            ranks = [np.argsort(np.argsort(v,axis=1),axis=1) for v in (source['scores'],a,b,c)]
            fusion = sum(np.exp((v-len(fit)+1)/4.) for v in ranks)
            for name,scores in [('SegmentTFIDF',a),('SegmentOverlap',b),('AnatomyOverlap',c),('RankFusion',fusion)]:
                pred = bank[scores.argmax(1)].tolist()
                (OUT/f'{f}_{name}.json').write_text(json.dumps(pred,ensure_ascii=False))
                if f!='test':
                    evaluate_t1(name,f,pred,train.iloc[valid].phrase.tolist())
        del full


if __name__=='__main__':
    with stage('segment_retrieval',__file__):
        main()
