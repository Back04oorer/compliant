"""Synthetic signals only, no CAN, ROS or dependency on local checkpoints."""
from types import SimpleNamespace
import unittest

import numpy as np

from next_nero.impedance import Recovery, SOFT
from next_nero.impedance_eval import Predictor, Scenario, repush_scenarios, score
from next_nero.pipeline import Monitor
from next_nero.stream import HISTORY, PERIOD
from factr2_next.inference.history_buffer import HistoryBuffer


class ImpedanceTest(unittest.TestCase):
    def setUp(self):
        self.control = Recovery()
        self.zero = np.zeros(7)
        self.axis = np.eye(7)[0]

    def signal(self, err, residual, ticks):
        return np.array([self.control.update(self.axis*err, self.zero, self.axis*residual)
                         for _ in range(ticks)])

    def push(self):
        self.signal(0., 0., 25)
        self.signal(.03, .25, 50)

    def test_contact_without_return_and_return_without_next_edge(self):
        self.push()
        self.assertTrue(np.all(self.signal(.03, .45, 300) == SOFT))
        self.assertTrue(np.all(self.signal(.02, .45, 300) == SOFT))

    def test_ramp_hold_and_back_to_soft(self):
        self.push()
        k = self.signal(.02, .1, 350)
        self.assertTrue(np.all(k[:59] == SOFT))
        self.assertEqual(k.max(), 1.)
        self.assertEqual(k[-1], SOFT)
        self.assertLess(np.abs(np.diff(k)).max(), .021)

    def test_noisy_residual_while_still_returning_then_new_push(self):
        self.push()
        first = self.signal(.02, .1, 320)
        self.assertEqual(first.max(), 1.)
        self.assertEqual(first[-1], SOFT)
        # Alternating residuals satisfy the original disturbance thresholds.
        # A steadily declining tracking error is not a second push.
        for i, err in enumerate(np.linspace(.02, .009, 800)):
            self.assertEqual(self.signal(err, .1 + .13*(i % 2), 1)[0], SOFT)
        self.assertTrue(np.all(self.signal(.025, .4, 50) == SOFT))
        second = self.signal(.012, .12, 340)
        self.assertEqual(second.max(), 1.)
        self.assertEqual(second[-1], SOFT)

    def test_short_excursion_does_not_rearm_after_return(self):
        self.push()
        self.signal(.02, .1, 320)
        self.signal(.022, .2, 2)
        for i in range(200):
            self.assertEqual(self.signal(.019, .1 + .13*(i % 2), 1)[0], SOFT)

    def test_small_outward_motion_interrupts_ramp_and_allows_next_release(self):
        self.push()
        first = self.signal(.02, .10, 75)
        self.assertGreater(first[-1], SOFT)
        # A small renewed displacement can occur while KP is already rising.
        next_push = self.signal(.0206, .22, 50)
        self.assertLess(next_push[0], first[-1])
        self.assertEqual(next_push[-1], SOFT)
        self.assertEqual(self.signal(.013, .10, 150).max(), 1.)

    def test_gap_does_not_turn_existing_error_into_new_push(self):
        self.push()
        self.signal(.02, .1, 130)
        self.control.update(.02*self.axis, self.zero, None)
        for i, err in enumerate(np.linspace(.02, .006, 400)):
            k = self.signal(err, .1 + .13*(i % 2), 1)[0]
            if i > 20:
                self.assertEqual(k, SOFT)

    def test_repush_requires_distinct_recoveries(self):
        cases = list(repush_scenarios(np.zeros((12, 7))))
        np.testing.assert_allclose(cases[1].force[500], -cases[1].force[50])
        self.assertFalse((cases[2].force[500]*cases[2].force[50]).any())
        k = np.full(cases[0].force.shape[:2], SOFT)
        k[160:410] = 1.
        k[610:860, 1:] = 1.
        k[425:490, 0] = 1.  # Two rises before the new push, none after.
        trace = dict(k=k, xyz=np.zeros_like(cases[0].force))
        result = score(cases[0], trace, trace)
        self.assertEqual(result['once_each'], 71)
        self.assertEqual(result['extra_ramps'], 1)
        self.assertEqual(result['ramp_started'], 71)

    def test_second_push_cancels_pending_ramp(self):
        self.push()
        self.signal(.02, .1, 30)
        self.assertTrue(np.all(self.signal(.03, .39, 100) == SOFT))

    def test_incomplete_return_cancels_pending_ramp(self):
        self.push()
        self.assertTrue(np.all(self.signal(.029, .1, 130) == SOFT))

    def test_gap_movement_or_new_shock_aborts_recovery(self):
        for cmd, residual in [(self.zero, None), (self.axis*.02, self.zero),
                              (self.zero, self.axis*1.5), (self.zero, self.axis*np.nan)]:
            self.control = Recovery()
            self.push()
            k = self.signal(.02, .1, 130)
            self.assertEqual(k[-1], 1.)
            self.assertLess(self.control.update(.02*self.axis, cmd, residual), 1.)
            self.assertEqual(self.signal(.02, .1, 25)[-1], SOFT)

    def test_predictor_matches_independent_monitors(self):
        rng = np.random.default_rng(2)
        norm = {k: rng.uniform(.1, 1, size=n).astype('f') for k, n in
                [('x_mean', 21), ('x_std', 21), ('y_mean', 7), ('y_std', 7)]}
        loaded = SimpleNamespace(model=lambda x: x[:, :, :7].mean(1) + x[:, -1, 7:14] - x[:, -2, 14:],
                                 normalization=norm)
        batch = Predictor(loaded, 2)
        monitors = [SimpleNamespace(loaded=loaded, buffer=HistoryBuffer(HISTORY), last=None)
                    for _ in range(2)]
        for i in range(HISTORY+3):
            samples = rng.normal(size=(4, 2, 7))
            out = batch.update(*samples)
            expected = [Monitor.update(mon, i*PERIOD, samples[:, j]) for j, mon in enumerate(monitors)]
            if i < HISTORY-1:
                self.assertIsNone(out)
            else:
                np.testing.assert_allclose(out, expected, atol=1e-5)

    def test_scoring_keeps_missed_trial_and_uses_last_loaded_sample(self):
        force = np.zeros((230, 2, 3))
        force[10:30, :, 0] = 10.
        xyz = np.zeros_like(force)
        xyz[229, :, 0] = (2., 10.)
        k = np.full((230, 2), SOFT)
        k[40:, 0] = .65
        result = score(Scenario('test', np.zeros((2, 7)), force),
                       dict(xyz=xyz), dict(xyz=xyz, k=k))
        self.assertEqual(result['ramp_started'], 1)
        self.assertEqual(result['median_ramp_delay_ms'], 100.)
        self.assertEqual(result['adaptive']['error2_mm'], 6.)
