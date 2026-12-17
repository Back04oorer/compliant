"""Offline only. Never open a real CAN socket or desktop window."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from next_nero import cli, twin_session
from next_nero.pipeline import Recording, profile
from next_nero.stream import HISTORY, PERIOD
from next_nero.twin import Twin


def sample():
    values = np.zeros((5, 7), np.float32)
    values[0] = values[2] = [.329, .392, .042, 1.641, .156, .335, 1.079]
    return values


class FakeMonitor:
    def __init__(self, *_):
        self.last = None
        self.buffer = SimpleNamespace(rows=[])

    def update(self, stamp, values):
        self.last = stamp
        self.buffer.rows.append(stamp)
        if len(self.buffer.rows) >= HISTORY:
            return values[3]


class TwinTest(unittest.TestCase):
    def test_no_pose_correction_and_causal_inputs(self):
        twin = Twin()
        data = sample()
        zero = np.zeros(7)
        start = twin.advance(0, data, zero)
        changed = data.copy()
        changed[0, 0] += .25
        changed[1] += .5
        changed[2, 1] += .1
        residual = np.array([5., 0., 0., 0., 0., 0., 0.])
        f = twin.advance(PERIOD, changed, residual)
        np.testing.assert_allclose(f.q[1:3], start.q[1:3], atol=1e-7)
        self.assertGreater(f.rmse[0, 0], 50)
        g = twin.advance(2*PERIOD, changed, zero)
        self.assertLess(g.q[1, 0], g.q[2, 0])
        self.assertGreater(g.q[2, 1], start.q[2, 1])
        self.assertAlmostEqual(twin.states[1].time, .02)
        h = twin.advance(4*PERIOD, changed, zero)
        self.assertEqual((h.segment, h.steps, twin.total), (2, 0, 2))
        np.testing.assert_array_equal(h.q[1], changed[0])
        np.testing.assert_array_equal(twin.states[1].qvel[twin.dof], changed[1])
        with self.assertRaises(ValueError):
            twin.advance(5*PERIOD, changed, np.full(7, np.nan))

    def test_cartesian_push_matches_joint_load(self):
        # Independent reference receives a Cartesian force at the wrist COM.
        # Supply the equivalent J^T F every 10 ms as an ideal NEXT estimate.
        twin = Twin()
        m = twin.model
        data = sample()
        twin.initialize(*data[:2])
        ref = mj.MjData(m)
        ref.qpos[:] = twin.states[0].qpos
        ref.ctrl[:] = twin.states[0].ctrl
        ref.ctrl[twin.act] = data[2]
        wrist = m.body("gripper_base").id
        errors = []
        for i in range(101):
            mj.mj_forward(m, ref)
            force = np.array([0., 12. if 20 <= i < 50 else 0., 0.])
            ref.xfrc_applied[wrist, :3] = force
            tau = np.zeros(m.nv)
            mj.mj_applyFT(m, ref, force, np.zeros(3), ref.xipos[wrist], wrist, tau)
            data[0], data[1] = ref.qpos[twin.qa], ref.qvel[twin.dof]
            f = twin.advance(i*PERIOD, data, -tau[twin.dof])
            errors.append(np.linalg.norm(f.xyz[1:3]-f.xyz[0], axis=1)*1000)
            mj.mj_step(m, ref, nstep=twin.substeps)
        peak = np.max(errors, axis=0)
        self.assertLess(peak[0], 0.5)
        self.assertGreater(peak[1], 5)

    def test_h5_replay_never_connects_and_rewarms(self):
        meta = profile("mit", "offline")
        with TemporaryDirectory() as tmp, patch.object(twin_session, "Monitor", FakeMonitor), \
                patch.object(twin_session, "listen", side_effect=AssertionError("CAN")):
            root = Path(tmp)
            rec = Recording(root/"demo.h5", meta)
            for k in range(120):
                if k == 60:
                    rec.pause()
                rec.add(k*PERIOD, sample())
            rec.close()
            args = SimpleNamespace(data=[rec.path], text=True, seconds=None, sign=1)
            twin_session.run(args, root, meta, "fake")
            folder, = (root/"twin").iterdir()
            scores = json.loads((folder/"summary.json").read_text())
            self.assertEqual((scores["segments"], scores["comparisons"]), (2, 20))
            with (folder/"motion.csv").open() as log:
                rows = list(csv.DictReader(log))
            self.assertEqual(len(rows), 22)
            self.assertEqual(int(rows[11]["timestamp_ns"]), 109*PERIOD)
            self.assertIsNotNone(rows[11]["raw_z_m"])
            self.assertNotIn(None, rows[11])

    def test_manual_realign_then_lost_stream(self):
        s = twin_session.Session(FakeMonitor(), -1)
        def feed():
            for i in range(120):
                if i == 52:
                    s.reset.set()
                if i == 57:
                    yield None
                    self.assertIsNone(s.latest)
                yield i*PERIOD, sample()
        with TemporaryDirectory() as tmp:
            s.consume(feed(), Path(tmp), True, None)
        frame, history, _ = s.latest
        self.assertEqual((frame.segment, frame.steps, len(history)), (3, 13, 14))
        self.assertEqual(s.twin.total, 19)

    def test_twin_menu(self):
        with patch("builtins.input", side_effect=["T", "b"]), patch("builtins.print"), \
                patch.object(cli, "execute") as execute:
            cli.menu(SimpleNamespace())
            self.assertEqual(execute.call_args.args[0].action, "twin")
