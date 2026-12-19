"""Synthetic landmark checks that can run without the competition files."""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pose_views import basis, level, simulate, encode, disagreement
from pose_factors import QueryView, conditions
from pose_train import text_parts
from pose_score import variants
import pandas as pd
import pytest


def mock_clip():
    t = np.linspace(0,2*np.pi,90)
    x = np.zeros((len(t),84,3),dtype=np.float32)
    x[:,:,:2] = [.50,.50]
    x[:,72,0],x[:,73,0] = .73,.27
    x[:,64,0],x[:,65,0] = .42,.58
    x[:,62:72,1] = .22
    for wrist,pose,side in ((21,77,-1),(0,76,1)):
        x[:,wrist,0] = .50+side*(.13+.1*np.sin(t))
        x[:,wrist,1] = .5+.15*np.cos(2*t)
        x[:,pose] = x[:,wrist]
        x[:,pose,2] = -1-.2*np.sin(t)
        x[:,wrist+1:wrist+21] = x[:,wrist:wrist+1]+np.random.default_rng(20).normal(0,.05,(1,20,3))
    return x


def test_rotated_depth_axis_recovers_true_coordinates():
    x = mock_clip()
    for seed in (34,135,762,605):
        corrupted = simulate(x,seed,0)
        b = basis(corrupted)
        np.testing.assert_allclose(b.T@b,np.eye(3),atol=1.e-5)
        assert np.linalg.det(b)>.999
        assert disagreement(corrupted)[0]>0
        assert disagreement(level(corrupted))[0]==0
        np.testing.assert_allclose(encode(level(corrupted),48,'level')[0],
                                   encode(x,48,'level')[0],atol=2.e-5)


def test_noise_tolerance_and_gaps():
    x = mock_clip()
    x[:,:21] = np.nan
    x[20:36,21:42] = np.nan
    y = simulate(x,370,.008)
    restored = level(y)
    assert np.array_equal(np.isnan(restored),np.isnan(y))
    assert disagreement(restored)[2] < .1
    for mode in ('level','smooth','anchor'):
        a,b,info = encode(restored,48,mode)
        assert a.shape==b.shape==(48,328)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert np.count_nonzero(a[:,144:279])==0
        assert info[0]==len(x)


def test_short_or_stationary_track_has_safe_fallback():
    x = mock_clip()[:3]
    x[:,:42] = np.nan
    np.testing.assert_allclose(basis(x),np.eye(3),atol=1.e-6)
    assert np.isfinite(encode(level(x),48,'level')[0]).all()


def test_perturbations_are_repeatable_and_do_not_edit_sources():
    x = mock_clip()
    copy = x.copy()
    np.testing.assert_array_equal(simulate(x,430001),simulate(x,430001))
    assert not np.array_equal(simulate(x,430001),simulate(x,530001))
    z = conditions(x,12)
    assert np.isnan(z['dropout'][:,:42]).any()
    np.testing.assert_array_equal(x,copy)


def test_query_view_does_not_allow_held_out_ids_to_address_other_rows():
    ids = np.array([4,6,17,30])
    v = QueryView(np.arange(8).reshape(4,2),ids)
    assert v[np.array([17,6]),1].tolist()==[5,3]
    with pytest.raises(AssertionError):
        v[np.array([5])]


def test_strict_translation_dictionary_and_replay():
    a = pd.DataFrame(dict(participant_id=['p','q','r']))
    b = pd.DataFrame(dict(participant_id=['q','p','z','s'],sign=['a','b','a b','c']))
    sp = {k:(np.array([0,2]),np.array([1])) for k in ('group0','retro')}
    args = (a,b,sp,np.array([0,1,2]))
    assert text_parts(*args,'strict0')[1].tolist()==[1,3]
    assert text_parts(*args,'retro')[1].tolist()==[0,1]


def test_test_predictions_do_not_use_synthetic_queries():
    v = variants('jitter','test')
    assert set(v)=={'old','corrected','trained','mix'}
    assert all(tag in ('clean','aligned') for files,_ in v.values() for _,_,tag in files)
    assert len(v['mix'][0])==4 and len(variants('jitter','strict0')['mix'][0])==2


def test_frozen_replay_compares_clean_rows_even_if_stress_comes_first(tmp_path,monkeypatch):
    import pose_eval as pe
    bank,val = np.array([0,1]),np.array([2])
    p = tmp_path/'earlier.pt'
    torch.save(dict(model=pe.Dense().state_dict(),train=bank,bank=bank,val=val,mu=0.,sd=1.),p)
    np.savez(p.with_suffix('.npz'),scores=np.array([[0.,1.]]))
    monkeypatch.setattr(pe,'DEV','cpu')
    monkeypatch.setattr(pe,'source',lambda *args:p)
    monkeypatch.setattr(pe,'rec_parts',lambda *args:(bank,bank,val,np.array([0,1,1])))
    def score(model,x,train,query,labels):
        v = x[query,0,0].numpy()
        z = np.column_stack([1-v,v])
        return np.stack([z,z])
    monkeypatch.setattr(pe,'calibrated',score)
    value = torch.ones(3,2,1,1)
    inputs = {'stress':value*0,'aligned':value*.25,'clean':value,'damaged':value*0}
    pred = pe.predict('T2','fold0','old',943,inputs,None)
    assert pred['clean'].argmax()==1 and pred['stress'].argmax()==0
