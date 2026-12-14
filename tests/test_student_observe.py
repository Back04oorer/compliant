"""Run in the Legion preview environment with the same PYTHONPATH as student_observe."""
from types import SimpleNamespace
from unittest.mock import Mock
import time

import numpy as np
import pytest


@pytest.fixture
def observer():
    import importlib.util
    if importlib.util.find_spec("live_preview") is None:
        pytest.skip("requires Legion preview environment")
    from sim.piper_fast_grasp import student_observe
    return student_observe


def test_observer_requires_fresh_matched_inputs(observer):
    ctrl = Mock()
    state = SimpleNamespace(stamp=time.monotonic())
    frame = SimpleNamespace(stamp=state.stamp, registration=1, pose=np.ones(7), error="")
    frame.registration = 0
    assert observer.predict(ctrl, state, frame) is None
    frame.registration = 1
    frame.error = "lost"
    assert observer.predict(ctrl, state, frame) is None
    frame.error = ""
    frame.stamp -= 1
    assert observer.predict(ctrl, state, frame) is None
    frame.stamp = time.monotonic()
    state.stamp -= 1
    assert observer.predict(ctrl, state, frame) is None
    ctrl.predict.assert_not_called()
    state.stamp = time.monotonic()
    assert observer.predict(ctrl, state, frame) is ctrl.predict.return_value
    def slow(*args):
        state.stamp -= 1
        return object()
    ctrl.predict.side_effect = slow
    assert observer.predict(ctrl, state, frame) is None


def test_observer_has_no_motion_keys(observer, monkeypatch):
    from contextlib import nullcontext
    from sim.piper_fast_grasp import student_right
    def forbidden(*args, **kw):
        pytest.fail("unexpected command bridge or movement")
    monkeypatch.setattr(student_right, "command_pipe", forbidden)
    monkeypatch.setattr(student_right, "StudentTrial", forbidden)
    monkeypatch.setenv("DISPLAY", ":test")
    monkeypatch.setenv("NERO_RIGHT_FOLLOWER_CAN", "serial:test")
    monkeypatch.setattr(observer, "resolve_can", lambda _: "test")
    intr = SimpleNamespace(fx=605., fy=605., ppx=320., ppy=240., coeffs=[0]*5)
    pipe = Mock()
    profile = pipe.start.return_value
    profile.get_stream.return_value.as_video_stream_profile.return_value.intrinsics = intr
    monkeypatch.setattr(observer.rs, "pipeline", lambda: pipe)
    keys = iter(map(ord, "rMNGSq"))
    monkeypatch.setattr(observer.cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(observer.cv2, "getWindowProperty", lambda *_: 1)
    for fn in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(observer.cv2, fn, Mock())
    monkeypatch.setattr(observer, "panel", Mock())
    state = SimpleNamespace(q=[0.]*7, width=.076)
    feedback = Mock(spec=["read"])
    def read():
        state.stamp = frame.stamp = time.monotonic()
        return state
    feedback.read.side_effect = read
    frame = SimpleNamespace(image=None, registration=1, pose=np.array([-.275,-.28,.02,1.,0.,0.,0.]), error="")
    vision = SimpleNamespace(error=None, frame=frame)
    monkeypatch.setattr(observer, "Vision", lambda *_, **kw: nullcontext(vision))
    monkeypatch.setattr(observer, "LiveFeedback", lambda *_: nullcontext(feedback))
    renderer = Mock()
    renderer.render.return_value = np.zeros((300,640,3), np.uint8)
    monkeypatch.setattr(observer.mujoco, "Renderer", lambda *a, **kw: nullcontext(renderer))
    ctrl = Mock(spec=["predict", "env"])
    ctrl.env.start_joints = np.zeros(7)
    monkeypatch.setattr(observer, "Controller", lambda: ctrl)
    observer.run()
    assert ctrl.predict.call_count == 5
    pipe.stop.assert_called_once()


def test_auto_cube_search_on_recorded_rgbd(observer):
    from pathlib import Path
    from black_cube import BlackCubeSearch
    from workspace_overlay import CALIBRATION, TrainingWorkspace
    import json

    folder = Path(__file__).resolve().parents[1]/"runs/black_cube_placement_20261211_120023_brSe"
    if not (folder/"capture.npz").exists():
        pytest.skip("requires recorded black cube placement")
    with np.load(folder/"capture.npz") as capture:
        images, depths, K = capture["bgr"], capture["z"], capture["K"]
    intr = SimpleNamespace(fx=K[0,0], fy=K[1,1], ppx=K[0,2], ppy=K[1,2], coeffs=[0]*5)
    area = TrainingWorkspace.from_camera(json.loads(CALIBRATION.read_text())["camera"]["serial"], intr)
    search = BlackCubeSearch(area, K)
    for i, (image, depth) in enumerate(zip(images, depths)):
        mask = search.find(image, depth)
        if i < 2:
            assert mask is None
    reference = observer.cv2.imread(str(folder/"initial_mask.png"), 0) > 0
    assert (mask & reference).sum() / (mask | reference).sum() > .9

    empty = image.copy()
    empty[211:269, 236:285] = 200
    assert search.candidate(empty, depth) is None
    assert search.candidate(image, np.zeros_like(depth)) is None

    second = empty.copy()
    second[211:269, 287:336] = image[211:269, 236:285]
    two_depths = depth.copy()
    two_depths[211:269, 287:336] = depth[211:269, 236:285]
    assert search.candidate(second, two_depths) is not None
    second[211:269, 236:285] = image[211:269, 236:285]
    assert search.candidate(second, two_depths) is None


def test_sim_and_deployment_generate_same_commands_from_feedback(observer):
    from sim.piper_fast_grasp.measured_ppo import MeasuredCubeEnv
    from sim.piper_fast_grasp.measured_control import PERIOD, slew

    from sim.piper_fast_grasp.student_right import ROOT
    ctrl = observer.Controller(ROOT/"outputs/pose_student/deployment_align_01/student.pt")
    sim = MeasuredCubeEnv()
    try:
        obs, _ = sim.reset(seed=1702)
        ref = sim.target.copy()
        vel = np.zeros(8)
        for k in range(25):
            action = np.array([.8, -.65, .6*np.cos(k), .1, -1. if k < 12 else 1.])
            ctrl.actor = SimpleNamespace(predict=lambda _: (action.copy(), None))
            fb = SimpleNamespace(q=sim.data.qpos[sim.qa].copy(), qd=sim.data.qvel[sim.dofs].copy(),
                                 width=sim.data.qpos[sim.fingers[0]]-sim.data.qpos[sim.fingers[1]], effort=0.)
            sent_action, desired, _ = ctrl.predict(fb, obs[:7])
            ref, vel = slew(desired, ref, vel, PERIOD)
            obs, *_ = sim.step(action)
            np.testing.assert_array_equal(sent_action, action)
            np.testing.assert_allclose(sim.target, ref, atol=1e-10, rtol=0)
    finally:
        sim.close()
        ctrl.env.close()
