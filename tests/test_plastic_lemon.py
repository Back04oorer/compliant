import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')
from sim.piper_fast_grasp import lemon_demo


def test_lemon_scale_and_passive_settling():
    model = mujoco.MjModel.from_xml_path(str(lemon_demo.ASSET/'scene.xml'))
    assert model.body('lemon').mass[0] == pytest.approx(.020)
    assert np.all(model.body('lemon').inertia > 0)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for name in ('lemon_visual', 'lemon_contact'):
        geom = model.geom(name)
        mesh = model.mesh(geom.dataid[0])
        start, count = mesh.vertadr[0], mesh.vertnum[0]
        vertices = model.mesh_vert[start:start+count] @ data.geom(name).xmat.reshape(3, 3).T
        np.testing.assert_allclose(np.ptp(vertices, axis=0), [.088, .061, .060], atol=1e-6)
    assert model.geom('lemon_visual').contype[0] == 0
    assert model.geom('lemon_visual').conaffinity[0] == 0
    mujoco.mj_step(model, data, nstep=2000)
    assert lemon_demo.supports(model, data) == {'table'}
    assert .028 < data.qpos[2] < .032
    assert np.linalg.norm(data.qvel) < .001


def test_lemon_demo_holds_with_both_fingers():
    result = lemon_demo.run()
    assert result['two_fingers_only']
    assert result['last_second_min_lift_mm'] >= 200
    assert result['last_second_max_drift_mm'] < 3


def test_lemon_camera_presets():
    model, data = lemon_demo.home()
    cam = mujoco.MjvCamera()
    lemon_demo.preview_camera(cam, model, data, '4')
    assert cam.type == mujoco.mjtCamera.mjCAMERA_FIXED
    assert cam.fixedcamid == model.camera('grasp_top').id
    lemon_demo.preview_camera(cam, model, data, '2')
    assert cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING
    assert cam.trackbodyid == model.body('lemon').id
    np.testing.assert_allclose(cam.lookat, data.body('lemon').xpos)
    lemon_demo.preview_camera(cam, model, data, '3')
    assert cam.type == mujoco.mjtCamera.mjCAMERA_FREE
    wide = cam.distance
    lemon_demo.preview_camera(cam, model, data, '1')
    assert cam.type == mujoco.mjtCamera.mjCAMERA_FREE
    assert 0 < cam.distance < wide
