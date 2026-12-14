"""Regression checks for the separate 2026-12-14 NERO reconstruction."""
from contextlib import closing
from itertools import product
import shutil

import mujoco
import numpy as np
import pytest

from sim.piper_fast_grasp.demo import geometry_actions
from sim.piper_fast_grasp.env import VerticalLift20Env
from sim.piper_fast_grasp.foundation_pose import camera_intrinsics
from sim.piper_fast_grasp.model import ARM_KP, D435_20261214, D435_CUBE, SCENES
from sim.piper_fast_grasp.topcam_scene import export_scene


def test_calibrated_camera_and_lift_volume():
    with closing(VerticalLift20Env(scene=SCENES['d435-right-20261214'])) as env:
        env.reset(seed=0)
        m, d = env.model, env.data
        camera = m.camera('grasp_top').id
        k = camera_intrinsics(m, camera, 640, 480)
        np.testing.assert_allclose(k, [[608.0568485, 0, 319.9995772],
                                      [0, 605.3933869, 243.4835555], [0, 0, 1]], atol=5e-5)
        optical = d.cam_xmat[camera].reshape(3, 3) @ np.diag([1., -1., -1.])
        np.testing.assert_allclose(optical, [[.00913534, -.80282479, .59614503],
                                             [-.99886972, .02048360, .04289184],
                                             [-.04664583, -.59586305, -.80173025]], atol=1e-8)
        np.testing.assert_allclose(d.cam_xpos[camera], [-.77573751, -.00811976, .48762191], atol=1e-8)
        np.testing.assert_allclose(d.body('base_link').xpos, 0)
        np.testing.assert_allclose(env.surface, .002)
        np.testing.assert_allclose(env.layout_center, [-.44, -.018])
        np.testing.assert_allclose(d.site_xpos[env.tip], [-.337, -.127, .138], atol=1e-5)
        # Conservative swept radius of the 40 mm cube at any yaw, during a vertical 20 cm lift.
        span = np.array([.025, .045]) + .029
        xy = zip(env.layout_center - span, env.layout_center + span)
        points = np.array(list(product(*xy, [env.surface, env.surface + .24])))
        uvz = (points - d.cam_xpos[camera]) @ optical @ k.T
        assert np.all(uvz[:, 2] > 0)
        uv = uvz[:, :2] / uvz[:, 2:]
        assert (uv > 0).all() and (uv < [640, 480]).all()
        assert (env.pads, env.box, env.table, env.pad_sites, env.tip) == ([12, 13], 1, 0, [1, 2], 0)


def test_arm_fit_is_scene_local_and_compatible_with_scripted_lift():
    with closing(VerticalLift20Env(scene=D435_20261214)) as env:
        env.reset(seed=0)
        np.testing.assert_allclose(env.kp, [231.34705, 242.22919, 142.20358, 127.31143,
                                            28.082006, 29.884721, 11.929994])
        np.testing.assert_allclose(env.model.dof_armature[env.dofs][0], .29979498)
        np.testing.assert_allclose(env.model.dof_frictionloss[env.dofs][0], .91022423)
        for action in geometry_actions(env, False, raise_height=.216):
            *_, info = env.step(action)
            if env.done:
                break
        assert info['success'] and info['height_m'] >= .20
    with closing(VerticalLift20Env(scene=D435_CUBE)) as original:
        assert SCENES['d435-right-cube'] == D435_CUBE
        np.testing.assert_array_equal(original.kp, ARM_KP)
        np.testing.assert_allclose(original.layout_center, [-.275, -.28])
        assert original.surface == 0.


def test_portable_scene_reloads_after_move(tmp_path):
    with closing(VerticalLift20Env(scene=D435_20261214)) as env:
        env.reset(options={'box_xy_yaw': [*env.layout_center, 0.]})
        filename = export_scene(env, tmp_path / 'scene')
        assert not any('file="/' in line for line in filename.read_text().splitlines())
        shutil.move(filename.parent, tmp_path / 'moved')
        model = mujoco.MjModel.from_xml_path(str(tmp_path / 'moved' / 'scene.xml'))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.site_xpos, env.data.site_xpos, atol=1e-9)
        np.testing.assert_allclose(data.ctrl, env.data.ctrl)


def test_export_preserves_mit_gravity_and_fitted_arm(tmp_path):
    pytest.importorskip('torch')
    from sim.piper_fast_grasp.mit_student import TOPCAM_SCENE
    from sim.piper_fast_grasp.train_mit_student import Plant

    gripper = tmp_path/'gripper.json'
    gripper.write_text('{"simulated_amplitude": 10}')
    with closing(Plant(100, TOPCAM_SCENE, gripper_config=gripper)) as env:
        env.apply_arm_fit(dict(kp=env.kp*1.02, kv=np.arange(1., 8.), armature=np.linspace(.1, .2, 7),
                               frictionloss=np.linspace(.3, .6, 7), delay_ms=0.))
        env.reset(seed=29)
        path = export_scene(env, tmp_path/'mit')
        model = mujoco.MjModel.from_xml_path(str(path))
        assert model.opt.noslip_iterations == 16
        assert model.body_gravcomp[env.box_body] == 0
        np.testing.assert_array_equal(model.body_gravcomp[model.dof_bodyid[env.dofs]], 1)
        for name in ('actuator_gainprm', 'actuator_biasprm', 'dof_armature', 'dof_frictionloss'):
            np.testing.assert_array_equal(getattr(model, name), getattr(env.model, name))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
        for field in ('qpos', 'qvel', 'ctrl'):
            np.testing.assert_array_equal(getattr(data, field), getattr(env.data, field))
