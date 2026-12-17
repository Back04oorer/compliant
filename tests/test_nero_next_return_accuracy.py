import contextlib
import io
import json
import os
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from next_nero import return_accuracy as ra
from next_nero.stream import MIT_TARGETS, JOINT_IDS, MOTOR_IDS, PERIOD


class ReturnTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/'20261215_test'
        self.folder.mkdir()
        self.messages = []
        self.m = ra.Meter(self.folder, lambda q: q[:3]*1000, self.messages.append)
        self.tick = 0

    def feed(self, mm, frames=1, cmd=0., kp=2.8):
        for _ in range(frames):
            self.tick += 1
            q = np.zeros(7)
            q[0] = mm*.001
            self.m.feed(self.tick*PERIOD, q, np.full(7, cmd), np.float32(kp))

    def begin(self):
        self.feed(3, 60)
        self.feed(23, 30)

    def test_return_and_review(self):
        self.begin()
        self.feed(16, 199, kp=8.)
        self.feed(7, 300)
        self.assertFalse(self.m.records)
        self.assertIn('4.00 mm', self.messages[-1])
        self.feed(4)
        r = json.loads((self.folder/'trials.jsonl').read_text())
        self.assertTrue(r['valid'])
        self.assertEqual(r['release_est_ns'], 90*PERIOD)
        self.assertEqual(r['max_kp_j1'], 8.)
        self.assertAlmostEqual(r['peak_mm'], 20.)
        self.assertAlmostEqual(r['error2_mm'], 4.)
        self.assertAlmostEqual(r['error5_mm'], 1.)
        self.assertAlmostEqual(r['target5_mm'], 4.)
        with np.load(self.folder/'trial_0001.npz') as data:
            self.assertEqual(data['stamp_ns'][-1], self.tick*PERIOD)
            self.assertEqual(data['q_rad'].shape[1], 7)
        self.begin()
        self.m.reject('提前退出')
        s = json.loads((self.folder/'summary.json').read_text())
        self.assertEqual((s['valid'], s['rejected']), (1, 1))
        self.assertAlmostEqual(s['error5_mm']['median'], 1.)
        with patch.object(ra, 'OUTPUT', self.folder.parent), contextlib.redirect_stdout(io.StringIO()) as out:
            ra.latest()
        self.assertIn('有效 1 轮 · 排除 1 轮', out.getvalue())

    def test_target_and_dropout(self):
        self.begin()
        self.feed(22, cmd=.005)
        self.begin()
        self.tick += 4
        self.feed(21)
        self.begin()
        self.feed(np.nan)
        self.assertEqual([r['reason'] for r in self.m.records], ['主臂目标变化', '采样中断', '数据无效'])

    def test_unstable_or_small(self):
        self.feed(3, 60)
        self.feed(4.5, 100)
        self.feed(10, 2)
        self.feed(3, 60)
        for i in range(200):
            self.feed(i/2, cmd=i*.002)
        self.assertIsNone(self.m.trial)
        self.assertFalse(self.m.records)

    def test_repush_and_hold(self):
        self.begin()
        self.feed(10, 220)
        self.feed(14, 4)
        self.assertFalse(self.m.records)
        self.feed(14, 276)
        r = self.m.records[-1]
        self.assertTrue(r['valid2'])
        self.assertFalse(r['valid'])
        self.assertEqual(ra.summary(self.m.records)['valid2'], 1)
        self.assertAlmostEqual(r['error5_mm'], 11.)
        self.assertIn('再次偏离', self.m.records[-1]['reason'])
        self.begin()
        self.feed(23, 1501)
        self.assertIn('未识别回程', self.m.records[-1]['reason'])
        self.assertEqual(ra.summary(self.m.records)['valid'], 0)

    def test_small_rebound_on_long_return_is_recorded(self):
        self.feed(3, 60)
        self.feed(203, 10)
        self.feed(15, 100)
        self.feed(18, 10)
        self.feed(5, 390)
        r = self.m.records[0]
        self.assertTrue(r['valid'])
        self.assertIn('rebound_ns', r)
        self.assertAlmostEqual(r['rebound_mm'], 3.)
        self.assertAlmostEqual(r['error5_mm'], 2.)

    def test_early_repush_or_target_motion_retains_raw_data_only(self):
        for cmd in (0., .02):
            self.begin()
            self.feed(10, 100)
            self.feed(16 if not cmd else 10, 400, cmd=cmd)
            r = self.m.records[-1]
            self.assertFalse(r['valid2'])
            self.assertFalse(r['valid'])
            self.assertIn('error5_mm', r)
            self.assertEqual(r['end_ns']-r['release_est_ns'], 5_000_000_000)
            with np.load(self.folder/f"trial_{r['id']:04d}.npz") as data:
                self.assertEqual(data['velocity_rad_s'].shape, data['motor_nm'].shape)
        self.assertEqual(ra.summary(self.m.records)['valid2'], 0)

    def test_late_dropout_keeps_only_valid_two_second_point(self):
        self.begin()
        self.feed(10, 240)
        self.m.reject('反馈中断')
        s = ra.summary(self.m.records)
        self.assertEqual((s['valid'], s['valid2']), (0, 1))
        self.assertAlmostEqual(s['median2_mm'], 7.)
        self.assertIn('单独统计', ra.describe(s))

    def test_rapid_retreat(self):
        self.feed(0, 55)
        self.feed(20)
        self.feed(15, 5)
        self.feed(4, 495)
        self.assertEqual(self.m.records[0]['peak_mm'], 20.)
        self.assertEqual(self.m.records[0]['release_est_ns'], 56*PERIOD)

    def test_observed_kp_without_trial_and_ring_wrap(self):
        trace = ra.GainTrace(self.messages.append, capacity=5)
        values = np.zeros((5, 7), dtype=np.float32)
        for i, kp in enumerate([8., 2.69, 3., 3.4, 7.9, 3., 2.69]):
            values[0, 0] = i
            trace.feed(i*PERIOD, values, kp)
        self.assertEqual(len(self.messages), 2)
        self.assertIn('检测到增硬', self.messages[0])
        self.assertIn('7.90', self.messages[1])
        trace.save(self.folder)
        with np.load(self.folder/'recent.npz') as d:
            np.testing.assert_array_equal(d['stamp_ns'], np.arange(2, 7)*PERIOD)
            np.testing.assert_array_equal(d['q_rad'][:, 0], np.arange(2, 7))
            self.assertEqual(d['kp_j1'].max(), 7.9)
        trace.feed(100*PERIOD, values, 8.)
        self.assertEqual(len(self.messages), 2)

    def test_watch_exits_on_follower_end(self):
        with subprocess.Popen(['sleep', '10']) as follower:
            def replay(iface, decoder):
                self.assertEqual(iface, 'offline_only')
                values = np.zeros((5, 7))
                for i in range(60):
                    values[0, 0] = 0. if i < 55 else .012
                    yield i*PERIOD, values, 2.8
                follower.terminate()
                follower.wait()
                yield None
                self.fail('Reader failed to stop with follower')

            try:
                with patch.dict(os.environ, NERO_RIGHT_FOLLOWER_CAN='offline_only'), \
                        patch.object(ra, 'listen', replay), patch.object(ra.signal, 'signal'), \
                        patch.object(ra, 'Jaw', return_value=lambda q: q[:3]*1000), \
                        contextlib.redirect_stdout(io.StringIO()):
                    ra.watch(self.folder, follower.pid)
            finally:
                if follower.poll() is None:
                    follower.terminate()
        r = json.loads((self.folder/'trials.jsonl').read_text())
        self.assertIn('测量结束', r['reason'])
        with np.load(self.folder/'recent.npz') as data:
            self.assertEqual(len(data['stamp_ns']), 60)

    def test_kp_belongs_to_complete_command(self):
        decoder = ra.GainDecoder()
        for i in range(5):
            stamp = i*PERIOD
            row = decoder.feed(stamp, JOINT_IDS[0], bytes(8))
            for ident in (*JOINT_IDS, *MOTOR_IDS):
                decoder.feed(stamp, ident, bytes(8))
            raw = bytearray(8)
            raw[3:5] = (23 if i < 3 else 65).to_bytes(2, 'big')
            for ident in MIT_TARGETS:
                decoder.feed(stamp, ident, raw)
            if i == 3:
                self.assertAlmostEqual(row[2], 23*500/4095)
        self.assertAlmostEqual(row[2], 65*500/4095)
        decoder.feed(stamp+1, MIT_TARGETS[0], bytes(8))
        self.assertAlmostEqual(decoder.kp, 65*500/4095)
