"""Synthetic checks for data isolation, missing streams and sequence alignment."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from transfer_match import match,without_left,missing,episodes,TupleNet,style_mix
from transfer_unseen import class_folds
from transfer_spot import sample
from transfer_slots import pool_weights,synth
from transfer_repeat import vote

def test_right_hand_has_no_left_input():
    x=torch.randn(3,20,361)
    z=without_left(x)
    assert torch.equal(z[:,:,12:185],x[:,:,12:185])
    assert z[:,:,185:].count_nonzero()==0
    assert z[:,:,[0,1,4,5,8,10]].count_nonzero()==0
    net=TupleNet('right').eval()
    with torch.no_grad():
        for a,b in zip(net(x),net(z)):torch.testing.assert_close(a,b)

def test_local_similarity_is_symmetric():
    a=torch.randn(7,10,4);b=torch.randn(8,10,4)
    torch.testing.assert_close(match(a,b),match(b,a).T)

def test_missing_is_local_and_non_destructive():
    torch.manual_seed(42)
    x=torch.randn(80,20,361);before=x.clone()
    z=missing(x)
    assert torch.equal(before,x)
    assert ((z!=x).any(-1).sum(-1)<=3).all()
    assert torch.equal(z[:,:,:12],x[:,:,:12])
    assert style_mix(x).isfinite().all()

def test_disjoint_novel_labels_and_one_support():
    y=np.repeat(np.arange(50),np.arange(50)%4+1)
    seen=[]
    for _,train,bank,valid in class_folds(y):
        assert not set(y[train])&set(y[valid])
        assert set(bank).isdisjoint(valid)
        assert all((y[bank]==i).sum()==1 for i in set(y[valid]))
        seen.extend(valid)
    assert len(seen)==len(set(seen))==len(y)-len(np.unique(y))

def test_episode_positive_identity_and_distinct_copies():
    y=np.repeat(np.arange(120),2)
    idx=episodes(np.arange(len(y)),y,42,8)
    a,b=np.split(idx,2,axis=1)
    assert np.all(y[a]==y[b]) and np.all(a!=b)

def test_slot_prior_and_sample_order():
    w=pool_weights(torch.tensor([3,8]),60)
    torch.testing.assert_close(w.sum(-1),torch.ones(2,11))
    assert (w[1,:8].argmax(1).diff()>0).all()
    x=torch.arange(60,dtype=torch.float32)[None,:,None]
    out=sample(x,torch.tensor([[.25,.75]]),torch.tensor([[.3,.3]]))
    assert (out.flatten().diff()>0).all()

def test_synthetic_clips_follow_targets():
    labels=torch.arange(23)
    x=labels.float()[:,None,None].expand(-1,20,5)
    seq,words=synth(x,labels,5)
    torch.testing.assert_close(seq[:,:,0],words[:,:4].repeat_interleave(15,dim=1).float())
    assert torch.all(words[:,4:]==-100)

def test_vote_aligns_by_spelling_and_discourages_repeats():
    bank=dict(estimate=np.array([2.]),words=np.array(['a','b']),token=np.array([[[0,1],[0,1]]]),
              logits=np.array([[[2.,0.],[1.,0.]]]))
    reverse=dict(bank,words=bank['words'][::-1],token=1-bank['token'])
    assert vote([bank,reverse])==['a b']
