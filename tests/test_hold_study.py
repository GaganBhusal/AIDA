import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from hold_predict import distance
from hold_frames import bounds

def test_dtw_can_align_delayed_step():
    a=torch.tensor([0.,0.,1.,1.,1.])
    b=torch.tensor([0.,0.,0.,1.,1.])
    cost=(a[:,None]-b).abs()[:,:,None]
    plain,warped=distance(cost,1)
    assert plain>0 and warped==0
    assert torch.allclose(distance(cost,0)[1],plain)
    assert torch.allclose(distance(cost.transpose(0,1),1)[1],warped)

def test_trim_never_drops_internal_holds():
    x=np.zeros((100,84,3))
    x[:,72,0]=1
    x[:5,:42]=np.nan
    x[-4:,:42]=np.nan
    x[25:75,0:21,0]=np.r_[np.linspace(0,1,10),np.ones(30),np.linspace(1,0,10)][:,None]
    a,b,l,r,u,v=bounds(x)
    assert (a,b)==(5,4)
    assert 0<u<=18 and 0<v<=18
    assert a+u<25 and len(x)-b-v>75
    assert bounds(x[:20])[-2:]==(0,0)
    assert bounds(np.nan_to_num(x)*0)[-2:]==(0,0)
