"""Validate the sweep sampling and scoring without a model or hardware."""
import unittest

import numpy as np

from next_nero.impedance import SOFT
from next_nero.impedance_report import metrics, summarize
from next_nero.impedance_sweep import select


class SweepTest(unittest.TestCase):
    def test_one_pose_per_cell_and_seeded_directions(self):
        xyz = np.array([[0., 0., .049], [.01, 0., .06], [.02, 0., .07], [-.001, 0., .07]])
        q = np.repeat(np.arange(4)[:, None], 7, axis=1)
        a = select(q, xyz, 2, np.random.default_rng(12))
        b = select(q, xyz, 2, np.random.default_rng(12))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(xyz[a[0][:, 0]], a[1])
        self.assertTrue(np.all(a[1][:, 2] >= .05))
        self.assertEqual(len(np.unique(np.floor(a[1]/.03), axis=0)), 2)
        np.testing.assert_allclose(np.linalg.norm(a[2], axis=1), 1)
        with self.assertRaises(ValueError):
            select(q, xyz, 3, np.random.default_rng(12))

    def test_contact_and_release_indices_keep_misses_and_flags(self):
        k = np.full((600, 4), SOFT)
        k[99:105, 0] = 1.
        k[100:300, 1] = 1.
        k[410:550, 1] = 1.
        k[161:, 2] = 1.
        fixed = np.zeros_like(k)
        fixed[99] = 11.
        fixed[100] = 12.
        fixed[299] = [6., 5., 4., 3.]
        fixed[599] = 1.
        adaptive = fixed.copy()
        adaptive[299] = [6., 2., 5., 3.]
        m = metrics(dict(k=k, fixed=fixed, adaptive=adaptive,
                         fixed_limit=np.array([1, 0, 0, 0], bool), adaptive_limit=np.zeros(4, bool),
                         adaptive_low=np.array([1, 0, 1, 0], bool), fixed_low=np.zeros(4, bool)))
        np.testing.assert_array_equal(m['trigger_ms'], [-1, 0, 610, -1])
        row = summarize(m)
        self.assertEqual(row['n'], 4)
        self.assertEqual(row['clean_n'], 2)
        self.assertEqual(row['early'], 1)
        self.assertEqual(row['hard5'], 1)
        self.assertEqual(row['retrigger'], 1)
        self.assertEqual(row['second_ms'], 3100.)
        self.assertEqual(row['peak_mm_p50'], 11.)
        self.assertEqual(row['adaptive2_mm_p50'], 4.)
        self.assertEqual(row['adaptive5_mm_p50'], 1.)
        self.assertEqual(row['better2'], 1)
        self.assertEqual(row['worse2'], 1)
        self.assertEqual(row['delay_ms'], 305.)
        self.assertEqual(row['clean_adaptive2_mm'], 2.5)
        m['trigger_ms'][:] = -1
        self.assertIsNone(summarize(m)['delay_ms'])
