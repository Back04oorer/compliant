"""Offline regressions for the time-aligned estimator. No log or GPU dependency."""
import numpy as np
import pytest
import torch

from sim.piper_fast_grasp.legion_audit import inference, triggered
from sim.piper_fast_grasp.legion_data import ACK, T, U, split
from sim.piper_fast_grasp.legion_fit import unforced
from sim.piper_fast_grasp.legion_observer import features, model
from sim.piper_fast_grasp.mit_fp_vision import plant


def stream(n=20):
    rows = torch.randn(2,n,37)*.01
    rows[:,:,T] = torch.arange(n)*.011
    rows[:,:,ACK] = rows[:,:,T]+.008
    return rows


def test_groups_never_split_within_one_bag():
    assert split('20261214_235312_session_1') == split('20261214_235312_session_2') == 'train'
    assert split('20261214_235949_session') == 'valid'
    assert split('20261215_000138_session') == 'test'


@pytest.mark.parametrize('width',[23,37])
def test_causal_targets_and_acks(width):
    rows = stream()[:,:,:width]
    changed = rows.clone()
    changed[:,11:,U] += .5
    changed[:,11:,ACK] += .002
    changed[:,12:,:7] *= -1
    torch.testing.assert_close(features(rows)[:,:12],features(changed)[:,:12])
    assert not torch.equal(features(rows)[:,12],features(changed)[:,12])


@torch.inference_mode()
def test_streaming_and_offline_equivalent():
    config = dict(reference=True,history=5,confirm=3)
    net = model(5).eval()
    rows = stream()
    out = inference(net,config,rows)
    for i in range(5,rows.shape[1]+1):
        new = inference(net,config,rows[:,max(0,i-8):i])
        for a,b in zip(out,new):
            torch.testing.assert_close(a[:,i-1],b[:,-1],rtol=1e-4,atol=1e-5)


def test_missing_and_duplicate_samples_do_not_create_a_load():
    rows = stream()
    rows[0,9:,T] += .06
    rows[1,9,T] = rows[1,8,T]
    est,p,valid = inference(model(5),dict(history=5,reference=True,confirm=3),rows)
    assert not valid[:,:4].any() and valid[:,4:9].all()
    assert not valid[:,9:13].any() and valid[:,13:].all()
    assert not p[~valid].any()
    assert torch.isfinite(est).all()


def test_original_trigger_is_not_a_single_sample_threshold():
    f = torch.zeros(3,20,3)
    f[1,5,1] = 5.
    f[2,5:7,1] = 5.
    active = triggered(f,torch.ones(3,20,dtype=torch.bool))
    assert not active[:2].any()
    assert not active[2,:6].any() and active[2,6]


def test_no_load_reference_is_independent_of_future_commands():
    e = plant()
    e.delayed_gripper()
    e.reset(seed=42)
    a = np.zeros((12,25))
    a[:,:7] = a[:,U] = e.data.qpos[e.qa]
    a[:,23] = .076
    a[:,T] = np.arange(len(a))*.01
    a[:,ACK] = a[:,T]+.009
    first = unforced(e,a,2,28,True)
    a[5:,14] += .02
    changed = unforced(e,a,2,28,True)
    np.testing.assert_allclose(first[:7,23:],changed[:7,23:],atol=1e-9)
    assert np.max(abs(first[7:,23:]-changed[7:,23:]))>1e-5
