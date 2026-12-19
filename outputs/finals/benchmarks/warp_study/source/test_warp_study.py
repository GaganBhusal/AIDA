"""Check the alignment objective against the earlier independent DTW implementation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
import numpy as np
from warp_train import paths,dtw_loss
from hold_predict import distance

def test_path_weights_and_optimum():
    weights=torch.tensor(paths())
    assert torch.allclose(weights.sum(0),torch.ones(weights.size(1)))
    torch.manual_seed(33)
    cost=torch.rand(4,7,6,6)
    exact=distance(cost.permute(2,3,0,1),1)[1]
    optimum=(cost.flatten(2)@weights).amin(2)
    assert torch.allclose(exact,optimum,atol=1e-6)

def test_alignment_gradients_and_duplicate_labels():
    torch.manual_seed(9)
    w=torch.tensor(paths())
    x=torch.randn(4,48,15,requires_grad=True)
    y=(x.detach()+torch.randn_like(x)*.4).requires_grad_()
    labs=torch.tensor([2,2,5,7])
    l=dtw_loss(x,y,labs,w)
    l.backward()
    assert all(torch.isfinite(z.grad).all() and z.grad.norm()>0 for z in [x,y])
    assert torch.allclose(l,dtw_loss(x,y[[1,0,2,3]],labs,w))
    assert l<dtw_loss(x,y.flip(0),labs,w)
