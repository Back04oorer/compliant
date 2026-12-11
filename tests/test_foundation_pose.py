"""Check camera/object frame conventions without reading the simulator in the adapter."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from sim.piper_fast_grasp.foundation_pose import BOX_SYMMETRIES, box_mask, policy_pose


def test_d435_right_projection_and_grasp_volume():
    from itertools import product
    from contextlib import closing
    from sim.piper_fast_grasp.env import VerticalLift20Env
    from sim.piper_fast_grasp.foundation_pose import camera_intrinsics
    from sim.piper_fast_grasp.model import D435_RIGHT

    with closing(VerticalLift20Env(scene=D435_RIGHT)) as env:
        env.reset(seed=41)
        camera = env.model.camera('grasp_top').id
        k = camera_intrinsics(env.model, camera, 640, 480)
        np.testing.assert_allclose(k, [[605.365906, 0, 327.237244],
                                      [0, 604.718628, 248.856873], [0, 0, 1]], atol=1e-5)
        optical = env.data.cam_xmat[camera].reshape(3, 3) @ np.diag([1, -1, -1])
        def project(points):
            pixels = (points - env.data.cam_xpos[camera]) @ optical @ k.T
            assert (pixels[:, 2] > 0).all()
            return pixels[:, :2] / pixels[:, 2:]
        np.testing.assert_allclose(project(np.array([[.38, 0, .018]])), [[118.2, -223.4]], atol=.1)
        # Include the box's swept XY radius at all yaws and the complete lift.
        extent = [.025 + .029, .045 + .029]
        bounds = zip(env.layout_center-extent, env.layout_center+extent)
        pixels = project(np.array(list(product(*bounds, (0, .277)))))
        assert (pixels > 0).all() and (pixels < [640, 480]).all()
        assert (env.xy_min < env.initial_box_xy_yaw[:2]).all()
        assert (env.xy_max > env.initial_box_xy_yaw[:2]).all()


def test_registration_mask_ignores_distant_id_pixels():
    seg = np.full((12, 18, 2), -1, dtype=int)
    seg[1:5, 3:9] = seg[10, 16] = (5, mujoco.mjtObj.mjOBJ_GEOM)
    seg[6:11, 1:7] = (5, mujoco.mjtObj.mjOBJ_SITE)
    mask = box_mask(seg, 5)
    assert mask.sum() == 24 and mask[1:5, 3:9].all()
    assert not box_mask(seg, 7).any()


def test_thirty_camera_frames_per_fifty_control_steps():
    from sim.piper_fast_grasp.pose_student import episode

    class Env:
        initial_box_xy_yaw = [0., 0., 0.]
        def reset(self, seed):
            self.steps, self.done = 0, False
            self.obs = np.zeros(25, dtype=np.float32)
            self.obs[3] = 1
            return self.obs, {}
        def step(self, action):
            self.steps += 1
            self.done = self.steps == 50
            return self.obs, 0., self.done, False, dict(success=False, first_grasp_s=None,
                first_liftoff_s=None, best_lift_m=0., elapsed_s=self.steps*.02, touched_both=False)

    env = Env()
    class Sensor:
        def estimate(self, initial):
            assert initial == (env.steps == 0)
            return env.obs[:7], 0.
    class Actor:
        def predict(self, obs):
            return np.zeros(5), None

    row = episode(env, 0, Actor(), Sensor(), 1, vision_hz=30)
    steps = [frame['step'] for frame in row['frames']]
    assert len(steps) == 30 and steps[:5] == [0, 2, 4, 5, 7]


def test_symmetric_box_camera_estimates_stay_on_teacher_quaternion_branch():
    world_from_camera = np.eye(4)
    world_from_camera[:3, :3] = Rotation.from_euler('xyz', [170, 15, -35], degrees=True).as_matrix()
    world_from_camera[:3, 3] = [.3, -.2, .8]
    world_from_box = np.eye(4)
    world_from_box[:3, 3] = [.39, .02, .03]
    previous = None
    for yaw in [40, 75, 115, 155, 190, 220]:
        rotation = Rotation.from_euler('xyz', [3, -5, yaw], degrees=True)
        world_from_box[:3, :3] = rotation.as_matrix()
        for symmetry in BOX_SYMMETRIES:
            camera_from_box = np.linalg.solve(world_from_camera, world_from_box)
            camera_from_box[:3, :3] = camera_from_box[:3, :3] @ symmetry
            pose = policy_pose(camera_from_box, world_from_camera, previous)
            np.testing.assert_allclose(pose[:3], world_from_box[:3, 3], atol=1e-7)
            expected = np.roll(rotation.as_quat(), 1)
            if previous is not None and previous @ expected < 0:
                expected = -expected
            np.testing.assert_allclose(pose[3:], expected, atol=1e-6)
        previous = pose[3:]


def test_student_labels_use_truth_but_actions_use_only_latest_camera_pose():
    from contextlib import closing
    from sim.piper_fast_grasp.env import VerticalLift20Env
    from sim.piper_fast_grasp.pose_student import episode

    class Sensor:
        def estimate(self, initial=False):
            # A deliberately biased estimate that differs from any sampled layout.
            return np.array([.31, .09, .03, 1., 0., 0., 0.], dtype=np.float32), 1.

    class Actor:
        def predict(self, obs):
            return obs[:5].copy(), None

    samples = []
    with closing(VerticalLift20Env()) as env:
        result = episode(env, 53001, Actor(), Sensor(), interval=2, teacher=Actor(), samples=samples)
    assert len(samples) == result['steps']
    assert len(result['frames']) == (len(samples) + 1) // 2
    for obs, target in samples:
        np.testing.assert_allclose(obs[:3], [.31, .09, .03], atol=1e-7)
        assert np.linalg.norm(obs[:3] - target[:3]) > .02


def test_round_cube_asset_and_pose_symmetries():
    from contextlib import closing
    from sim.piper_fast_grasp.env import VerticalLift20Env
    from sim.piper_fast_grasp.foundation_pose import CUBE_SYMMETRIES
    from sim.piper_fast_grasp.model import D435_CUBE

    with closing(VerticalLift20Env(scene=D435_CUBE)) as env:
        env.reset(seed=41)
        mesh = env.model.mesh('cube_40mm_R3')
        assert env.model.geom_dataid[env.box] == mesh.id
        vertices = env.model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0]+mesh.vertnum[0]]
        np.testing.assert_allclose(np.ptp(vertices, axis=0), 2 * env.box_half_extents, atol=1e-6)
        np.testing.assert_allclose(env.box_half_extents, .020)
        assert env.corner_radius == .003 and abs(env.start_z - .020) < .0005
        assert len(CUBE_SYMMETRIES) == 24
        nominal = Rotation.from_euler('z', 32, degrees=True)
        for symmetry in CUBE_SYMMETRIES:
            pose = np.eye(4)
            pose[2, 3] = .5
            pose[:3, :3] = nominal.as_matrix() @ symmetry
            recovered = policy_pose(pose, np.eye(4), None, CUBE_SYMMETRIES)
            np.testing.assert_allclose(recovered[3:], np.roll(nominal.as_quat(), 1), atol=1e-6)
