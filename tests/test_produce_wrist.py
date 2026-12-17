"""r11 simulator checks. No live devices."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from scripts.produce_wrist import evaluate as e
from scripts.produce_wrist import policy as p
from sim.piper_fast_grasp import produce_recovery_loop as r10
from sim.piper_fast_grasp.produce_once import Lock
from sim.piper_fast_grasp.produce_recovery import OUT as RECOVERY
from sim.piper_fast_grasp.produce_vision import Track


def lock(xy, yaw):
    T = np.eye(4)
    T[:2, 3] = xy
    T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    return Lock("banana", Track("banana-1", T, 0.0, hits=3))


def test_workspace_center_and_all_rotations():
    for sx in (-1, 1):
        for sy in (-1, 1):
            corner = p.CENTER + p.HALF * [sx, sy]
            for theta in np.linspace(-np.pi, np.pi, 25):
                assert e.supported_lock(lock(corner, theta))
            assert not e.supported_lock(lock(corner + [sx * 0.0001, 0], 0.0))
    assert not e.supported_lock(lock(p.CENTER, np.nan))


def test_requires_fresh_stable_frames_and_restores_r10(monkeypatch):
    obj = lock(p.CENTER + p.HALF, np.pi / 2)
    raw = SimpleNamespace(
        labels={"banana": "banana-1  FP 3D  EDGE"},
        poses={"banana": obj.track.pose},
        count={"banana": 1},
        models=SimpleNamespace(support={"banana": 0.019}),
    )
    cam = e.Camera.__new__(e.Camera)
    monkeypatch.setattr(e.refill.RGBD, "poll", lambda self: (0.0, raw))
    original = r10.supported
    with e.experiment(None):
        f = r10.FreshView()
        _, frame = cam.poll()
        assert "EDGE" in raw.labels["banana"]
        assert "EDGE" not in frame.labels["banana"]
        for t in [0.0, 0.07, 0.14]:
            f.update(frame, t, t + 0.1)
            assert (f.latest is not None) == (t == 0.14)
        f.update(frame, 0.21, 0.45)
        assert f.latest is None
    assert r10.supported is original
    assert not r10.supported(p.CENTER, np.pi / 2)


@pytest.mark.skipif(not (RECOVERY / "trim.npz").is_file(), reason="local r10 weights")
def test_rotation_comes_from_policy():
    # Same pose, distinct sampled policy actions. No overwriting by the old folded yaw.
    obj = lock(p.CENTER, -1.2)
    a = e.SimWrist.trained()
    a.edge = e.loop.load("range.npz")["edge"]
    a.trim = e.loop.load("trim.npz")["trim"]
    for angle in [0.21, -0.87]:
        a.select = lambda obs, theta=angle: np.array([theta, 0.0, 0.0, 0.0])
        a.begin(obj, [*a.home, 0.076])
        assert a.angle == angle
        assert a.locked[1] == pytest.approx(-1.2)


@pytest.mark.skipif(
    not all((p.OUT / f).is_file() for f in ("selected.npz", "dev_065.npz")),
    reason="r11 training weights",
)
def test_export_matches_trainer():
    torch = pytest.importorskip("torch")
    from scripts.produce_wrist import train

    net = train.model(19, 4)
    saved = p.Network(p.OUT / "selected.npz")
    with torch.no_grad():
        for i, layer in enumerate(net[::2]):
            layer.weight.copy_(torch.tensor(saved.w[f"w{i}"].T))
            layer.bias.copy_(torch.tensor(saved.w[f"b{i}"]))
        data = np.load(p.OUT / "dev_065.npz")
        obs = train.encode(data["seeds"], data["poses"])
        idx, off, _, _ = train.act(net, obs, 0.25, greedy=True)
        expected = np.column_stack((p.ANGLES[idx], off.tanh().numpy()))
    actual = np.stack(
        [
            saved(p.features(pos[:2], pos[2], p.NAMES[k % 3]))
            for k, pos in zip(data["seeds"], data["poses"])
        ]
    )
    np.testing.assert_allclose(actual, expected, atol=1.0e-6)


@pytest.mark.parametrize("head", ["residual", "margin"])
def test_combined_actor_round_trip(tmp_path, head):
    rng = np.random.default_rng(35)
    weights = {}
    for j, (inputs, outputs) in enumerate([(19, 48), (48, 32), (32, 4)]):
        weights[f"w{j}"] = rng.normal(0, 0.1, (inputs, outputs))
        weights[f"b{j}"] = rng.normal(0, 0.1, outputs)
    file = tmp_path / "test.npz"
    np.savez(file, **weights)
    obs = p.features(p.CENTER + p.HALF, 0.8, "banana")
    base = p.Network(file)(obs)
    coef = rng.normal(0, 0.05, (26, 6))
    np.savez(file, **weights, **{head: coef})
    net = p.Network(file)
    encoder = p.margin_input if head == "margin" else p.residual_input
    expected = p.augment(base, encoder(obs, base) @ coef)
    assert expected.shape == (9,)
    np.testing.assert_allclose(net(obs), expected)


def test_grid_covers_all_three_classes_and_four_corners():
    from scripts.produce_wrist.grid import jobs

    data = list(jobs(lambda obs: np.zeros(4)))
    assert len(data) == 1800
    poses = np.array([job[1] for job in data])
    np.testing.assert_allclose(poses.min(0)[:2], p.CENTER - p.HALF)
    np.testing.assert_allclose(poses.max(0)[:2], p.CENTER + p.HALF)
    assert len(np.unique(poses[:, 2])) == 24
    assert np.unique(poses, axis=0, return_counts=True)[1].tolist() == [3] * 600
