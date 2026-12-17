"""Independent, causal MuJoCo rollouts driven only by MIT targets and joint loads."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from sim.piper_fast_grasp.model import D435_20261214, assemble_scene
from .stream import PERIOD

# Column order in the CSV, dashboard and error accumulators.
ARMS = ("real", "next", "zero", "raw")
DT = PERIOD * 1e-9


def arm_model():
    # Same fitted dynamics and free-space assumptions as next_sysid_sessions.
    root = assemble_scene(D435_20261214, gravity_compensated=True)
    world = root.find("worldbody")
    world.remove(world.find("body[@name='box']"))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    return model


@dataclass(frozen=True)
class Frame:
    stamp: int
    segment: int
    steps: int
    q: np.ndarray
    xyz: np.ndarray
    cmd: np.ndarray
    motor: np.ndarray
    residual: np.ndarray
    torque: np.ndarray
    rmse: np.ndarray  # rows NEXT, zero, raw; columns TCP mm and joint degrees


class Twin:
    def __init__(self, sign=-1):
        if sign not in (-1, 1):
            raise ValueError("力矩方向应为 ±1")
        self.sign = sign
        m = self.model = arm_model()
        self.substeps = round(DT / m.opt.timestep)
        if not np.isclose(self.substeps*m.opt.timestep, DT):
            raise ValueError("仿真步长无法对齐 NEXT")
        names = [f"joint{i}" for i in range(1, 8)]
        self.qa = [m.joint(n).qposadr[0] for n in names]
        self.dof = [m.joint(n).dofadr[0] for n in names]
        self.act = [m.actuator(n).id for n in names]
        self.tip = m.site("jaw_center").id
        self.states = [mj.MjData(m) for _ in ARMS]
        self.segment = self.total = 0
        self.sums = np.zeros((3, 2))
        self.last = None

    def initialize(self, q, v):
        self.segment += 1
        self.steps = 0
        self.errors = np.zeros_like(self.sums)
        for i, d in enumerate(self.states):
            mj.mj_resetData(self.model, d)
            d.qpos[self.qa] = q
            # Reference is a static FK and gravity query. Only rollouts need velocity.
            if i:
                d.qvel[self.dof] = v
            for j, opening in enumerate((.038, -.038), 1):
                name = f"gripper_joint{j}"
                d.joint(name).qpos[0] = d.actuator(name).ctrl[0] = opening

    def advance(self, stamp, values, residual):
        q, v, cmd, motor = values[:4]
        if not np.isfinite([q, v, cmd, motor, residual]).all():
            raise ValueError("无效的七轴数据")
        ref, nxt, zero, raw = self.states
        if self.last is None or stamp - self.last != PERIOD:
            self.initialize(q, v)
        else:
            # The inputs held since k-1 predict k. Never correct rollouts from q[k].
            for d in (nxt, zero, raw):
                mj.mj_step(self.model, d, nstep=self.substeps)
                if not np.isclose(d.time, (self.steps+1)*DT) or not np.isfinite(d.qpos).all():
                    raise RuntimeError("仿真积分异常")
            self.steps += 1
        self.last = stamp
        ref.qpos[self.qa] = q
        mj.mj_forward(self.model, ref)
        # Motor residual is an effort opposing the load in static equilibrium.
        # Its physical sign on NERO is an experimental hypothesis, logged explicitly.
        for d, tau in ((nxt, self.sign*residual), (zero, 0.),
                       (raw, ref.qfrc_bias[self.dof] - motor)):
            d.ctrl[self.act] = cmd
            d.qfrc_applied[self.dof] = tau
            mj.mj_fwdPosition(self.model, d)  # site positions after the final substep
        angles = np.stack([d.qpos[self.qa] for d in self.states])
        xyz = np.stack([d.site_xpos[self.tip] for d in self.states])
        if self.steps:
            err = np.column_stack((np.sum(((xyz[1:]-xyz[0])*1000)**2, axis=1),
                                   np.mean(np.degrees(angles[1:]-angles[0])**2, axis=1)))
            self.errors += err
            self.sums += err
            self.total += 1
        return Frame(stamp, self.segment, self.steps, angles, xyz, cmd.copy(), motor.copy(),
                     residual.copy(), nxt.qfrc_applied[self.dof], np.sqrt(self.errors/max(1, self.steps)))
