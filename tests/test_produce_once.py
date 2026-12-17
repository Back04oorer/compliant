from threading import Event
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('mujoco')
from sim.piper_fast_grasp.produce_once import Lock, OneShot, Selection, execute, arc, flow, toss
from sim.piper_fast_grasp.produce_once_check import SimFollower


def test_single_lock_requires_fresh_stable_pose():
    selector = Selection()
    pose = np.eye(4)
    pose[:3, 3] = [-.43, -.015, .022]
    view = SimpleNamespace(count={'carrot': 7}, models=SimpleNamespace(support={'carrot': .014}),
                           labels={'carrot': 'carrot-1 FP 3D'}, poses={'carrot': pose})
    assert selector.update(view, 1., 1.03)[0] is None
    lock = selector.update(view, 1.1, 1.15)[0]
    assert lock.track.uid == 'carrot-7' and lock.track.stamp == 1.1
    assert selector.update(view, 1.2, 1.45)[0] is None
    view.labels['lemon'] = 'lemon-1 FP 2D'
    assert selector.update(view, 1.5, 1.53)[0] is None
    del view.labels['lemon']
    view.labels['carrot'] += ' EDGE'
    assert selector.update(view, 1.6, 1.63)[0] is None
    view.poses.clear()
    assert selector.update(view, 1.7, 1.73)[0] is None


@pytest.fixture
def actor():
    if not (flow.INCLINE/'selected.npz').exists() or not arc.BASE.exists():
        pytest.skip('Needs local one-shot checkpoints')
    return OneShot()


@pytest.mark.parametrize('name', toss.NAMES)
def test_real_loop_uses_measured_state_and_one_release(actor, name, monkeypatch):
    sim = SimFollower(name)

    def forbidden(*args, **kwargs):
        pytest.fail('No dynamics step, planner or IK on the control side')

    for method in ('reset', 'tick', 'solve', 'plan', 'handoff', 'move', 'transit', 'throw_start'):
        monkeypatch.setattr(actor, method, forbidden)
    report = execute(actor, Lock(name, sim.track), sim.read, sim, time.monotonic, Event(), pace=False)
    assert sim.events == ['start']+['target']*report['steps']+['hold']
    assert report['flow_ticks'] == report['open_tick']+22
    assert len([r for r in sim.targets if r['phase']=='close']) == 28
    assert sim.targets[-1]['phase'] == 'swing'
    assert len({r['pose_time'] for r in sim.targets}) == 1
    assert len({r['image_time'] for r in sim.targets}) == report['steps']
    assert len({tuple(r['q_in']) for r in sim.targets}) > 90
    gaps = [.076]+[r['target'][7] for r in sim.targets]
    assert max(abs(np.diff(gaps))) < .00160001
    assert sim.result()['tray']


def test_stop_does_not_restart(actor):
    stop = Event()
    sim = SimFollower('carrot')

    def rpc(op, **request):
        result = sim(op, **request)
        if len(sim.targets) == 4:
            stop.set()
        return result

    assert execute(actor, Lock('carrot', sim.track), sim.read, rpc, time.monotonic, stop, pace=False) is None
    assert sim.events == ['start']+['target']*4+['hold']


def test_missing_ack_holds_without_reissuing(actor):
    sim = SimFollower('lemon')

    def rpc(op, **request):
        result = sim(op, **request)
        if op == 'target':
            return 'wait_for_pose'
        return result

    with pytest.raises(RuntimeError, match='回执'):
        execute(actor, Lock('lemon', sim.track), sim.read, rpc, time.monotonic, Event(), pace=False)
    assert sim.events == ['start', 'target', 'hold']


def test_stale_pose_does_not_start(actor):
    sim = SimFollower('banana')
    sim.track.stamp -= .4
    with pytest.raises(ValueError, match='过期'):
        execute(actor, Lock('banana', sim.track), sim.read, sim, time.monotonic, Event(), pace=False)
    assert not sim.events


def test_scaled_banana_uses_training_mesh_height(actor):
    sim = SimFollower('banana')
    sim.track.pose[2, 3] = .0119
    lock = Lock.camera('banana', sim.track, .01051906)
    execute(actor, lock, sim.read, sim, time.monotonic, Event(), pace=False)
    assert sim.track.pose[2, 3] == .0119
    assert actor.locked[0][2] == pytest.approx(.02241906)
    assert sim.result()['tray']
