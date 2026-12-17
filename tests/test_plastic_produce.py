import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')
from sim.piper_fast_grasp import lemon_demo, produce_demo


def test_standalone_props_settle_and_keep_separate_contact_shapes():
    model = mujoco.MjModel.from_xml_path(str(produce_demo.ASSET/'scene.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=2800)
    mujoco.mj_forward(model, data)
    for name, parts in [('banana', 7), ('carrot', 3)]:
        body = model.body(name)
        assert body.mass[0] == pytest.approx(.020)
        assert np.all(body.inertia > 0)
        assert body.geomnum[0] == parts + 1
        visual = model.geom(name+'_visual')
        assert visual.contype[0] == visual.conaffinity[0] == 0
        assert lemon_demo.supports(model, data, name) == {'table'}
        assert np.linalg.norm(data.joint(name+'_free').qvel) < .01
        mesh = model.mesh(visual.dataid[0])
        start = mesh.vertadr[0]
        vertices = model.mesh_vert[start:start+mesh.vertnum[0]]
        pose = data.geom(visual.id)
        world = vertices @ pose.xmat.reshape(3, 3).T + pose.xpos
        assert -.001 < world[:, 2].min() < .001
        assert np.ptp(world[:, 0]) == pytest.approx(.206 if name == 'banana' else .227, abs=.003)


@pytest.mark.parametrize('name', ['banana', 'carrot'])
def test_three_prop_pick(name):
    result = lemon_demo.run(root=produce_demo.scene(), target=name, **produce_demo.MOTION[name])
    assert result['two_fingers_only']
    assert result['last_second_min_lift_mm'] >= 200
    assert result['last_second_max_drift_mm'] < 3
