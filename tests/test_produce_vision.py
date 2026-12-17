import unittest
from unittest.mock import patch

import numpy as np

try:
    import cv2
except ImportError as error:
    raise unittest.SkipTest('Requires the FoundationPose environment') from error

from sim.piper_fast_grasp import produce_vision as v
from sim.piper_fast_grasp import produce_visual_loop as loop


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.t = v.Tracker(None)
        self.poses = dict.fromkeys(v.NAMES, np.eye(4))

    def send(self, stamp):
        self.t.accept(stamp, {n: (uid, self.poses[n])
                              for n, (uid, _) in self.t.request().items()}, 1.)

    def test_hold_release_refill_and_delayed_results(self):
        t = self.t
        self.send(.1)
        self.assertFalse(t.ready(.1))
        self.send(.2)
        self.assertEqual(t.ready(.21), set(v.NAMES))
        t.grasp('banana')
        self.send(.3)
        self.assertEqual(t.tracks['banana'].stamp, .2)
        self.assertEqual(t.updates_while_held, dict(banana=0, carrot=1, lemon=1))
        self.assertEqual(t.ready(.31), {'carrot', 'lemon'})
        self.assertNotIn('banana', t.request())
        with self.assertRaises(ValueError):
            t.release('lemon')
        t.release('banana')
        t.accept(.4, {'banana': ('banana-1', np.eye(4))}, 1.)
        self.assertNotIn('banana', t.tracks)
        self.send(.5)
        self.assertNotIn('banana', t.ready(.51))
        self.send(.6)
        self.assertEqual(t.tracks['banana'].uid, 'banana-2')
        self.assertEqual(t.tracks['carrot'].uid, 'carrot-1')

    def test_reversed_or_moved_target_requires_confirmation(self):
        self.send(.1)
        self.poses['carrot'] = np.diag([-1., -1., 1., 1.])
        self.send(.2)
        self.assertNotIn('carrot', self.t.ready(.21))
        self.send(.3)
        self.assertIn('carrot', self.t.ready(.31))
        self.poses['carrot'] = self.poses['carrot'].copy()
        self.poses['carrot'][0, 3] += .04
        self.send(.4)
        self.assertNotIn('carrot', self.t.ready(.41))
        self.assertEqual(self.t.tracks['carrot'].uid, 'carrot-2')

    def test_occlusion_expiry_and_out_of_order(self):
        self.send(.1)
        self.send(.2)
        with self.assertRaises(ValueError):
            self.send(.19)
        self.assertFalse(self.t.ready(.41))
        self.poses['banana'] = None
        self.send(.42)
        self.assertNotIn('banana', self.t.ready(.43))
        self.send(.75)
        self.assertNotIn('banana', self.t.tracks)

    def test_selector_masks_stale_and_never_reads_object_truth(self):
        table = loop.VisualTable()
        table.vision = self.t
        self.poses['carrot'] = self.poses['lemon'] = None
        self.send(.05)
        self.send(.1)
        table.d.time = .12
        with patch.object(type(table.d), 'body', side_effect=AssertionError):
            agent = loop.Selector(None, 1)
            self.assertEqual(agent.choose(table), 'banana')
            np.testing.assert_array_equal(loop.ppo.pose(table, 'banana')[0], np.zeros(3))
            table.d.time = .35
            with self.assertRaises(loop.Unavailable):
                agent.choose(table)

    def test_preview_detects_low_lemon_and_edge_without_changing_policy(self):
        rgb = np.zeros((480, 640, 3), np.uint8)
        depth = np.zeros((480, 640), np.float32)
        K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.]])
        base = np.diag([1., -1., -1., 1.])
        base[:3, 3] = [*v.CENTER, .63]
        rgb[110:150, 260:344] = (255, 210, 0)
        depth[110:150, 260:344] = .585
        rgb[270:310, 100:270] = (255, 210, 0)
        depth[270:310, 100:270] = .605
        self.assertFalse(v.detections(rgb, depth, K, base))
        found = v.detections(rgb, depth, K, base, preview=True)
        self.assertEqual(set(found), {'banana', 'lemon'})

    def test_preview_identity_does_not_imply_valid_pose(self):
        from types import SimpleNamespace
        from sim.piper_fast_grasp import produce_camera as camera
        models = SimpleNamespace(K=np.eye(3), base=np.eye(4))
        models.base[2, 3] = -1.
        view = camera.CameraView(models)
        rgb = np.zeros((480, 640, 3), np.uint8)
        depth = np.zeros((480, 640), np.float32)
        mask = depth.astype(bool)
        mask[100:150, 240:350] = True
        det = {'banana': (mask, np.tile([-.57, .0, .02], (500, 1)))}
        with patch.object(camera, 'detections', return_value=det), patch.object(
                view, 'locate', return_value=('FP 2D', (295, 125))):
            for stamp in (1., 1.1):
                view.update(rgb, depth, stamp)
                self.assertEqual(view.labels['banana'], 'banana-1  FP 2D  EDGE')
            view.update(rgb, depth, 2.)
            self.assertTrue(view.labels['banana'].startswith('banana-1'))
        view.update(rgb, depth, 2.1)
        self.assertEqual(view.labels, {})
        with patch.object(camera, 'detections', return_value=det), patch.object(
                view, 'locate', return_value=('FP 2D', (295, 125))):
            view.update(rgb, depth, 3.)
            self.assertTrue(view.labels['banana'].startswith('banana-2'))

    def test_color_and_metric_size(self):
        rgb = np.zeros((480, 640, 3), np.uint8)
        depth = np.zeros((480, 640), np.float32)
        K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.]])
        base = np.diag([1., -1., -1., 1.])
        base[:3, 3] = [*v.CENTER, .63]
        for y, length, color, z in [(120, 190, (255, 247, 0), .59),
                                    (240, 150, (255, 128, 0), .59),
                                    (360, 85, (255, 247, 0), .57)]:
            rgb[y:y+30, 210:210+length] = color
            depth[y:y+30, 210:210+length] = z
        self.assertEqual(set(v.detections(rgb, depth, K, base)), set(v.NAMES))
        self.assertFalse(v.detections(rgb, depth*0, K, base))


class PreviewTests(unittest.TestCase):
    def test_center_support_requires_surrounding_depth(self):
        from sim.piper_fast_grasp.produce_camera import supported_center
        mask = np.ones((30, 30), bool)
        mask[12:18, 12:18] = False
        self.assertTrue(supported_center(mask, 15, 15))
        mask[15:, 15:] = False
        self.assertFalse(supported_center(mask, 15, 15))
        self.assertFalse(supported_center(mask, -1, 15))
        self.assertFalse(supported_center(np.zeros_like(mask), 15, 15))

    def test_table_fit_requires_spatial_support(self):
        from sim.piper_fast_grasp.produce_tabletop import table_plane
        K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.]])
        base = np.diag([1., -1., -1., 1.])
        base[:3, 3] = [*v.CENTER, .63]
        depth = np.full((480, 640), .626)
        depth[130:210, 230:380] -= .03
        depth[:, :120] = np.nan
        np.testing.assert_allclose(table_plane(depth, K, base), [0, 0, .004], atol=1e-6)
        depth[60:, :] = 0
        self.assertIsNone(table_plane(depth, K, base))
        self.assertIsNone(table_plane(np.full_like(depth, .58), K, base))

    def test_leaf_cannot_cancel_lemon_or_be_used_as_carrot_root(self):
        K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.]])
        base = np.diag([1., -1., -1., 1.])
        base[:3, 3] = [*v.CENTER, .63]
        hsv = np.zeros((480, 640, 3), np.uint8)
        hsv[160:205, 210:295] = [22, 230, 220]
        hsv[270:310, 170:320] = [10, 225, 240]
        hsv[270:310, 320:400] = [36, 220, 200]
        depth = np.full((480, 640), .59)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        det = v.detections(rgb, depth, K, base, preview=True)
        self.assertEqual(set(det), {'carrot', 'lemon'})
        self.assertFalse(det['carrot'][0][:, 320:].any())
        hsv[270:310, 320:400] = [22, 230, 220]
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        self.assertNotIn('lemon', v.detections(rgb, depth, K, base, preview=True))

    def test_table_prior_alone_cannot_verify_a_pose(self):
        from sim.piper_fast_grasp.produce_tabletop import PreviewModels
        m = PreviewModels.__new__(PreviewModels)
        m.support = {'lemon': .022}
        pose = np.eye(4)
        pose[:3, 3] = [*v.CENTER, .024]
        cloud = np.tile([*v.CENTER, .043], (500, 1))
        m.plane = None
        self.assertIsNone(m.refine('lemon', pose.copy(), cloud))
        m.plane = np.zeros(3)
        m.tree = {'lemon': v.cKDTree(np.array([[0., 0., .022]]))}
        m.normals = {'lemon': np.array([[0., 0., 1.]])}
        self.assertIsNotNone(m.refine('lemon', pose.copy(), cloud))
        self.assertIsNone(m.refine('lemon', pose.copy(), cloud + [.05, 0, 0]))
        self.assertIsNone(m.refine('lemon', pose.copy(), cloud - [0, 0, .035]))

    def test_batch_excludes_new_and_lost_targets(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from sim.piper_fast_grasp import produce_camera as camera
        est = {n: SimpleNamespace(pose_last=object()) for n in v.NAMES}
        models = SimpleNamespace(K=np.eye(3), base=np.eye(4), est=est)
        models.base[2, 3] = -1.
        batch = Mock(side_effect=lambda names, *_: {n: object() for n in names})
        view = camera.CameraView(models, batch)
        mask = np.ones((12, 12), bool)
        det = {n: (mask, np.tile([-.57, .0, .02], (500, 1))) for n in est}
        with patch.object(camera, 'detections', return_value=det), patch.object(
                view, 'locate', return_value=('FP 2D', (5, 5))):
            self.assertEqual(view.track(None, None, 1.)[1], 0)
            batch.assert_not_called()
            self.assertEqual(view.track(None, None, 1.1)[1], 3)
            est['banana'].pose_last = None
            det['carrot'][1][:, 0] += .1
            self.assertEqual(view.track(None, None, 1.2)[1], 1)
            batch.assert_called_with(['lemon'], None, None)
            self.assertEqual(view.count['carrot'], 2)
            self.assertEqual(view.count['banana'], 1)

    def test_worker_drops_backlog_and_stale_overlays(self):
        from threading import Event
        from types import SimpleNamespace
        from sim.piper_fast_grasp import produce_camera as camera
        started, release, finished = Event(), Event(), Event()
        processed = []

        def track(rgb, depth, stamp):
            processed.append(stamp)
            if stamp == 1:
                started.set()
                release.wait(3)
            else:
                finished.set()
            return (), 0

        live = camera.LivePreview(SimpleNamespace(track=track, poses={}, draw=lambda rgb, marks, text: marks))
        live.result = (1., ('old',), 1)
        live.worker.start()
        try:
            with patch.object(camera, 'perf_counter', return_value=1.25):
                self.assertEqual(live.frame(None, None, 1.), ('old',))
            self.assertTrue(started.wait(2))
            with patch.object(camera, 'perf_counter', return_value=1.3):
                self.assertEqual(live.frame(None, None, 1.1), ())
                live.frame(None, None, 1.2)
            release.set()
            self.assertTrue(finished.wait(2))
        finally:
            release.set()
            live.close()
        self.assertEqual(processed, [1., 1.2])
        self.assertFalse(live.worker.is_alive())


if __name__ == '__main__':
    unittest.main()
