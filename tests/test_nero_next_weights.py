"""Offline checks for known-load validation. No driver, CAN or ROS needed."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    import pinocchio as pin
except ModuleNotFoundError as exc:
    if exc.name != "pinocchio":
        raise
    raise unittest.SkipTest("weights requires the Legion Pinocchio environment") from exc

from next_nero import weights as w


class WeightTests(unittest.TestCase):
    def test_inverted_weight_preset(self):
        args = w.argparse.Namespace(inverted_1kg=True, grams=None, point_mm=None, demo=False)
        with patch("builtins.input", side_effect=AssertionError("unexpected prompt")):
            geom = w.parameters(args)
        self.assertEqual(args.grams, [1000.])
        self.assertEqual(args.point_mm, [0., 0., 100.])
        self.assertEqual(args.point_source, "photo_estimate_inverted_bolt")
        stamps, raw = w.synthetic(geom, 1000., 149, inverted_1kg=True)
        q = w.stable_pose(stamps, raw)
        ref = geom.reference(q, 1000.)
        # Moving the center of mass along the vertical force line preserves all torques.
        np.testing.assert_allclose(ref, w.Geometry([50., 0., 100.]).reference(q, 1000.), atol=1e-7)
        np.testing.assert_allclose(ref, [0., 3.782, -1.100, -3.643, .362, 0., -1.348], atol=.001)
        for mass, point in (([200.], None), (None, [0., 0., 120.])):
            args.grams, args.point_mm = mass, point
            with self.assertRaises(ValueError):
                w.parameters(args)

    def test_photo_point_is_only_for_inverted_preset(self):
        for point, expected in ((None, [0., 0., 129.]), ([1., 2., 90.], [1., 2., 90.])):
            args = w.argparse.Namespace(inverted_1kg=False, grams=None, point_mm=point, demo=True)
            w.parameters(args)
            self.assertEqual(args.point_mm, expected)
            self.assertFalse(hasattr(args, "point_source"))

    def test_torque_is_potential_energy_derivative(self):
        # Use FK only, independent of the Jacobian and the point-shift code.
        for point in ([0., 0., 0.], [15., -30., 143.]):
            geom = w.Geometry(point)
            data = geom.model.createData()

            def potential(q):
                pin.forwardKinematics(geom.model, data, geom.configuration(q))
                frame = pin.updateFramePlacement(geom.model, data, geom.frame)
                z = (frame.translation + frame.rotation @ (np.array(point)*.001))[2]
                return .25 * 9.80665 * z

            for q in (np.zeros(7), np.array([.7, -.3, .4, .5, .2, -.2, .3])):
                step = 1e-6
                fd = np.array([(potential(q+d)-potential(q-d))/(2*step)
                               for d in step*np.eye(7)])
                ref = geom.reference(q, 250.)
                np.testing.assert_allclose(ref, fd, atol=1e-8)
                np.testing.assert_allclose(geom.reference(q, 500.), ref*2)
                self.assertAlmostEqual(ref[0], 0.)

    def test_increment_and_raw_error_are_distinct(self):
        ref = np.array([0., -2., 1., 0., 0., 0., 0.])
        empty = np.full((2, 7), .25)
        loaded = empty + ref
        loaded[:, 1] += [-.1, .3]
        rows = list(w.compare(ref, empty, loaded, ref))
        self.assertIsNone(rows[0]["relative_pct"])
        self.assertAlmostEqual(rows[1]["bias_nm"], .1)
        self.assertAlmostEqual(rows[1]["relative_pct"], 5.)
        self.assertAlmostEqual(rows[1]["mae_nm"], .2)
        self.assertAlmostEqual(rows[1]["rmse_nm"], np.sqrt(.05))
        self.assertAlmostEqual(rows[2]["raw_mae_nm"], .25)
        self.assertAlmostEqual(rows[2]["mae_nm"], 0.)
        self.assertAlmostEqual(rows[1]["a_abs_error_nm"], 0.)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"summary.csv"
            for n in (1, 2):
                w.report(path, n, 250, rows)
            with path.open() as f:
                saved = list(csv.DictReader(f))
            self.assertEqual(len(saved), 14)
            self.assertEqual(saved[0]["relative_pct"], "")
            self.assertEqual(saved[-1]["trial"], "2")

    def test_no_silent_splicing_or_mismatched_pose(self):
        geom = w.Geometry([0., 0., 129.])
        ts, raw = w.synthetic(geom, 0., 150)
        q = w.stable_pose(ts, raw)
        with self.assertRaises(w.Retry):
            w.stable_pose(ts, raw, q+np.deg2rad(.51))
        with self.assertRaises(w.Retry):
            w.stable_pose(ts[1:], raw[:-1]*np.nan)
        ts[50:] += w.PERIOD
        with self.assertRaises(w.Retry):
            w.stable_pose(ts, raw)
        with patch.object(w, "listen", return_value=iter(zip(ts, raw))):
            with self.assertRaises(w.Retry):
                w.capture("no-hardware", 150)
        ts[50:] -= w.PERIOD
        raw[5, 0, 4] += np.deg2rad(.26)
        with self.assertRaises(w.Retry):
            w.stable_pose(ts, raw)

    def test_bad_inputs(self):
        for value in ([], [0], [-1], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                w.parameters(w.argparse.Namespace(grams=value, point_mm=[0]*3))
        for value in ([1., 2.], [0., np.nan, 1.]):
            with self.assertRaises(ValueError):
                w.Geometry(value)
