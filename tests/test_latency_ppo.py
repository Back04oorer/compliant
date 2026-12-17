"""Only simulated MIT dynamics, no real control or sensors."""
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def task():
    for module in ('torch','mujoco','gymnasium','scipy'):
        pytest.importorskip(module)
    from sim.piper_fast_grasp import latency_ppo
    return latency_ppo


def test_seeded_profiles(task):
    profiles = [task.sample(i) for i in range(256)]
    assert profiles == [task.sample(i) for i in range(256)]
    assert task.NOMINAL in profiles
    assert {p[2] for p in profiles} == set(range(1,6))
    for dt,tau,delay,speed,lag in profiles:
        assert 10 <= dt <= 17 and 60 <= tau <= 160 and 100 <= speed <= 180
        assert 60 <= lag <= 150


def test_exploration_does_not_change_runtime(task):
    src = task.p.network()
    weights = task.parameters(src)
    same = task.perturb(weights,np.zeros(7,dtype='f'))
    changed = task.perturb(weights,np.ones(7,dtype='f'))
    for before,after,trial in zip(weights,same,changed):
        np.testing.assert_array_equal(before,after)
        assert before.shape == trial.shape
    assert not np.array_equal(changed[-1],weights[-1])
    assert src[0].in_features == 12 and src[-1].out_features == 5


@pytest.mark.skipif('MIT_PPO_STEP' not in os.environ,reason='optional native sampling library')
def test_slew_native_matches_original_and_respects_physical_clock(task,tmp_path,monkeypatch):
    config = tmp_path/'gripper.json'
    config.write_text('{"simulated_amplitude":10}')
    monkeypatch.setattr(task.p.Plant,'gripper_config',config)
    env = task.p.Sampler(Path(os.environ['MIT_PPO_STEP']),100,task.TOPCAM_SCENE)
    import ctypes
    variable = env.library.advance_slew_ticks
    variable.argtypes = [*env.advance.argtypes,ctypes.c_double]
    variable.restype = None

    def advance(dt,speed,legacy=False):
        env.reset(seed=103)
        env._arm_control(env.target[:7])
        argv = (env.model._address,env.data._address,env.ids.ctypes.data,
                env.metrics.ctypes.data,.01,env.start_z,dt)
        if legacy:
            env.advance(*argv)
        else:
            variable(*argv,speed*5e-7)
        assert env.data.time-env.start_time == pytest.approx(dt*.001)
        assert env.metrics[0] == pytest.approx(.038-dt*speed*5e-7)
        return env.data.qpos.copy(),env.data.qvel.copy(),env.metrics.copy()

    for a,b in zip(advance(10,160,True),advance(10,160)):
        np.testing.assert_array_equal(a,b)
    advance(14,100)
    advance(17,180)
