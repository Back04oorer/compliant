"""Offline checks for known-load validation. No driver, CAN or ROS needed."""
from contextlib import redirect_stdout
import csv
import io
import json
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
        series = np.tile(ref, (len(loaded), 1))
        rows = list(w.compare(series, empty, loaded, ref, *w.pose_change(np.zeros(7), None)))
        self.assertIsNone(rows[0]["raw_relative_pct"])
        self.assertFalse(rows[0]["pair_warning"])
        self.assertAlmostEqual(rows[1]["raw_bias_nm"], .35)
        self.assertAlmostEqual(rows[1]["raw_abs_error_nm"], .35)
        self.assertAlmostEqual(rows[1]["raw_relative_pct"], 17.5)
        self.assertAlmostEqual(rows[1]["raw_rmse_nm"], np.sqrt((.15**2+.55**2)/2))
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

    def test_pose_warning_keeps_loaded_series_and_retries(self):
        geom = w.Geometry([0., 0., 100.])
        args = w.argparse.Namespace(demo=False, seconds=1, grams=[1000.], inverted_1kg=True)
        n = w.HISTORY-1 + 100
        ts, raw = w.synthetic(geom, 0., n, inverted_1kg=True)
        moving = raw.copy()
        moving[5, 0, 4] += np.deg2rad(.26)
        load = raw.copy()
        load[:, 0, 6] += np.deg2rad(3.7)
        load[:, 0, 1] += np.deg2rad(np.linspace(-.2, 0., n))
        load[:, 2] = load[:, 0]
        ref = np.stack([geom.reference(q, 1000.) for q in load[w.HISTORY-1:, 0]])
        self.assertGreater(np.ptp(ref[:, 1]), 1e-5)
        windows = [zip(ts, raw), zip(ts, moving), zip(ts, load)]
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with patch.object(w, "listen", side_effect=windows), patch("builtins.input", side_effect=["r"]*3), \
                    patch.object(w, "estimate", side_effect=[np.full_like(ref, .2), ref+.2]), \
                    redirect_stdout(output):
                w.measure(args, geom, None, "offline", folder)
            self.assertIn("J7 +3.700°", output.getvalue())
            self.assertIn("J5", json.loads((folder/"retries.jsonl").read_text())["reason"])
            for index, values in enumerate((raw, moving, load), 1):
                with np.load(folder/f"attempt_{index:03d}.npz") as data:
                    np.testing.assert_array_equal(data["stamp_ns"], ts)
                    for j, name in enumerate(w.KEYS):
                        np.testing.assert_array_equal(data[name], values[:, j])
            with np.load(folder/"trial_01.npz") as data:
                self.assertEqual(data["attempt"], 3)
                np.testing.assert_array_equal(data["next_stamp_ns"], ts[w.HISTORY-1:])
                np.testing.assert_allclose(data["ref_series_nm"], ref)
                np.testing.assert_allclose(data["ref_nm"], ref.mean(axis=0))
                np.testing.assert_array_equal(data["pose_warning"], [False]*6 + [True])
                self.assertTrue(data["pair_warning"])
                self.assertLess(data["pose_delta_deg"][1], 0.)
            with (folder/"summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 7)
            self.assertEqual(rows[0]["pose_warning"], "False")
            self.assertEqual(rows[-1]["pose_warning"], "True")
            self.assertAlmostEqual(float(rows[-1]["pose_delta_deg"]), 3.7, places=4)
            for row in rows:
                self.assertEqual(row["pair_warning"], "True")
                self.assertAlmostEqual(float(row["mae_nm"]), 0.)
                self.assertAlmostEqual(float(row["raw_mae_nm"]), .2)

    def test_partial_attempts_survive_gaps_and_interrupts(self):
        ts, raw = w.synthetic(w.Geometry([0., 0., 129.]), 0., 150)
        with self.assertRaises(w.Retry):
            w.stable_pose(ts[1:], raw[:-1]*np.nan)
        ts[50:] += w.PERIOD
        with self.assertRaises(w.Retry):
            w.stable_pose(ts, raw)

        def interrupted():
            yield ts[0], raw[0]
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            cases = [(zip(ts, raw), w.Retry, 51), ([(ts[0], raw[0]), None], w.Retry, 1),
                     (interrupted(), KeyboardInterrupt, 1), ([], w.Retry, 0)]
            for i, (rows, error, length) in enumerate(cases, 1):
                with patch.object(w, "listen", return_value=iter(rows)), self.assertRaises(error):
                    w.record_attempt(folder, i, 1, 1000., 150, w.capture("offline"))
                with np.load(folder/f"attempt_{i:03d}.npz") as data:
                    np.testing.assert_array_equal(data["stamp_ns"], ts[:length])
                    np.testing.assert_array_equal(data[w.KEYS[0]], raw[:length, 0])
                    self.assertEqual(data["expected_count"], 150)
                    self.assertEqual(data["grams"], 1000.)

    def test_bad_inputs(self):
        for value in ([], [0], [-1], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                w.parameters(w.argparse.Namespace(grams=value, point_mm=[0]*3))
        for value in ([1., 2.], [0., np.nan, 1.]):
            with self.assertRaises(ValueError):
                w.Geometry(value)
