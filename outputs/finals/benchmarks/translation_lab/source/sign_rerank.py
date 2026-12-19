"""Compare structure-preserving retrieval, conditional decoder scoring and generation."""
import json
import numpy as np
import torch
from torch.nn import functional as F

from sign_lab import OUT,log,stage,dataset,t1_splits,evaluate_t1,digest
from sign_translate import Translator


@torch.inference_mode()
def likelihood(folder,tag,raw,fit,valid,bank,indices):
    state = torch.load(folder/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert np.array_equal(state['fit'],fit) and np.array_equal(state['valid'],valid)
    arch,mode,transfer,aux,mask,mix = state['recipe']
    assert mode=='word'
    vocab = json.loads((folder/(tag+'.json')).read_text())
    table = {w:i for i,w in enumerate(vocab)}
    model = Translator(arch,len(vocab),len(state['words']),mask)
    model.load_state_dict(state['state'])
    model.eval()
    x = ((raw[valid]-state['mean'])/state['sd']).clamp(-5,5)
    z,h = model.encode(x)
    import unicodedata
    sequences = [torch.tensor([1]+[table[w] for w in unicodedata.normalize('NFC',s).split()]+[2]) for s in bank]
    y = torch.nn.utils.rnn.pad_sequence(sequences,batch_first=True)
    values = []
    for j in range(indices.shape[1]):
        chosen = y[indices[:,j]]
        logits,_ = model.decode(z,h,chosen[:,:-1])
        nll = F.cross_entropy(logits.transpose(1,2),chosen[:,1:],ignore_index=0,reduction='none')
        values.append((-nll.sum(1)/(chosen[:,1:]!=0).sum(1)).numpy())
    return np.stack(values,axis=1)


def run():
    train,test,x = dataset('T1')
    raw = torch.from_numpy(x)
    splits = t1_splits(train)
    splits['test'] = np.arange(len(train)),np.arange(len(train),len(raw))
    folder = OUT/'translators'
    for f,(fit,valid) in splits.items():
        bank = train.iloc[fit].phrase.to_numpy()
        ranks = []
        for name in ('retrieval','SegmentTFIDF','SegmentOverlap','AnatomyOverlap'):
            data = np.load(OUT/f'{f}_{name}.npz')
            assert np.array_equal(data['fit'],fit) and np.array_equal(data['valid'],valid)
            ranks.append(np.argsort(np.argsort(data['scores'],axis=1),axis=1))
        fusion = sum(np.exp((r-len(fit)+1)/4.) for r in ranks)
        indices = np.argsort(-fusion,axis=1)[:,:12]
        baseline = np.take_along_axis(fusion,indices,axis=1)
        models = ['gru_base','gru_concepts','tcn_concepts']
        tags = [f'{f}_{name}_42' for name in models]
        conditional = np.mean([likelihood(folder,tag,raw,fit,valid,bank,indices) for tag in tags],axis=0)
        def scale(a):
            return (a-a.mean(1,keepdims=True))/a.std(1,keepdims=True).clip(.001)
        generated = np.array([json.loads((folder/(tag+'.pred.json')).read_text()) for tag in tags]).T
        def choose(values):
            return bank[indices[np.arange(len(valid)),values.argmax(1)]]
        ranked = choose(scale(baseline)+.55*scale(conditional))
        # Only allow free generation when the leading retrievals have weak agreement.
        fallback = np.where(baseline[:,0]<2.1,generated[:,2],ranked)
        options = {'DecoderRank':ranked,'DecoderOnlyRank':choose(conditional),'ConfidenceGate':fallback}
        for name,texts in options.items():
            path = OUT/f'{f}_{name}.json'
            path.write_text(json.dumps(texts.tolist(),ensure_ascii=False))
            log.add('predictions',track='T1',model=name,split=f,sha256=digest(path))
            if f!='test':
                evaluate_t1(name,f,texts.tolist(),train.iloc[valid].phrase.tolist())


if __name__=='__main__':
    with stage('conditional_decoding',__file__):
        run()
