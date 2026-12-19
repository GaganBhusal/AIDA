"""Invariants for the stream study. No competition data required."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from stream_model import SentenceModel, augment, choose_bank, valid_mask, warp
from stream_data import T, dictionary
from train_stream_lab import splice


def test_filter_uses_whole_tokens_only_and_preserves_phrases():
    phrases = ['one two','twenty two','none']
    labels = ['one','two','two','one two','tw','twentyfive','notseen']
    keep,shared,stats = dictionary(phrases,labels)
    assert keep.tolist()==[True,True,True,False,False,False,False]
    assert shared=={'one','two'} and stats['covered']==3 and stats['complete']==1
    assert stats['partial_or_complete']==2 and stats['with_multiword']==4
    assert phrases==['one two','twenty two','none']


def test_matched_bank_is_disjoint_and_matches_counts():
    lab = np.asarray(list('aabbcdddeefghijj'))
    idx = np.arange(len(lab))
    exact = idx<5
    matched = choose_bank(lab,idx,exact,'matched',42)
    assert not set(matched)&set(idx[exact])
    assert len(set(matched))==5
    assert Counter(Counter(lab[matched]).values())==Counter(Counter(lab[exact]).values())


@pytest.mark.parametrize('mode',['none','speed','mask','occlusion','combined','splice'])
def test_padding_and_input_immutability(mode):
    n = torch.tensor([16,67,128])
    x = torch.randn(3,T,178)*valid_mask(n,T)[:,:,None]
    original = x.clone()
    aug,ln = augment(x,n,mode)
    assert aug.shape==x.shape and torch.isfinite(aug).all()
    assert not torch.count_nonzero(aug[~valid_mask(ln,T)])
    torch.testing.assert_close(original,x)


def test_warp_endpoints_and_order():
    lengths = torch.tensor([21,100,128])
    x = torch.arange(T,dtype=torch.float32)[None,:,None].expand(3,-1,2)
    z,n = warp(x,lengths,torch.tensor([.85,1.11,1.15]))
    for i,k in enumerate(n):
        assert z[i,0,0]==0
        assert abs(float(z[i,k-1,0])-(int(lengths[i])-1))<.001
        assert (z[i,:k,0].diff()>=0).all()


def test_splice_keeps_both_sequences_and_reference_order():
    n = torch.tensor([25,40,120])
    x = valid_mask(n,T)[:,:,None]*torch.tensor([1.,2.,3.])[:,None,None]
    y,lens,texts = splice(x,n,['a','b','c'],np.random.default_rng(2))
    assert len(texts)==5 and sorted(texts[3:])==['a b','b a']
    assert lens[3:].tolist()==[65,65]
    for row,phrase in zip(y[3:],texts[3:]):
        expected = torch.cat([x[ord(c)-97,:n[ord(c)-97]] for c in phrase.split()])
        torch.testing.assert_close(row[:65],expected)
        assert not torch.count_nonzero(row[65:])


@torch.no_grad()
def test_encoder_prefix_and_padding():
    torch.manual_seed(42)
    model = SentenceModel(24).eval()
    x = torch.randn(2,33,178)
    lengths = torch.tensor([14,33])
    z,m,h = model.encode(x,lengths)
    x[:,10:] += 40
    other,_,_ = model.encode(x,lengths)
    torch.testing.assert_close(z[:,:10],other[:,:10])
    assert not torch.count_nonzero(z[~m])
    short,sm,sh = model.encode(x[:1,:14],lengths[:1])
    torch.testing.assert_close(other[:1,:14],short,atol=1e-5,rtol=1e-4)
    token = torch.ones(1,1,dtype=torch.long)
    assert model.decode(short,sm,sh,token)[0].shape==(1,1,24)
