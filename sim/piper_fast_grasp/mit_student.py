"""Measured-state Student for a gravity-compensated, zero desired velocity MIT follower."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from .env import VerticalLift20Env
from .model import D435_CUBE, URDF
from .student_guard import StudentGuard

PROFILE = "mit_sysid_121443_v3"
CHECKPOINT = Path(__file__).resolve().parents[2]/"outputs/pose_student"/PROFILE/"student.pt"
FIT_SHA256 = "2efb0df2d593e1a4ae0e3a2dcd153e73159525c68af366ec91c1a5223385d0f3"
MAX_STEPS = 450
OPEN, APPROACH, CLOSE, LIFT = range(4)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def network():
    return nn.Sequential(nn.Linear(7, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))


def load(path=CHECKPOINT):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["profile"], saved["fit_sha256"], saved["scene"], saved["urdf"]) != (
            PROFILE, FIT_SHA256, digest(D435_CUBE), digest(URDF)):
        raise ValueError("MIT Student 权重与辨识、场景或 URDF 版本不符")
    actor = network()
    actor.load_state_dict(saved["actor"])
    if not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise ValueError("MIT Student 权重无效")
    return actor.eval()


@dataclass(frozen=True)
class Progress:
    xy: np.ndarray
    yaw: float
    home_z: float
    previous: np.ndarray
    stage: int = OPEN
    closing_steps: int = 0


def observation(progress, pose, tip, axes, width, surface, j6):
    """Latch the first camera pose. While occluded, never chase the lifted object."""
    if progress is None:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(pose[3:7], dtype=float))
        mat = rotation.reshape(3, 3)
        edge = mat[:, np.argmin(abs(mat[2]))]
        progress = Progress(pose[:2].copy(), np.arctan2(edge[1], edge[0]), tip[2], tip)
    p = progress
    stage = p.stage
    yaw = p.yaw - np.arctan2(-axes[1, 0], -axes[0, 0])
    yaw = (yaw + np.pi/4) % (np.pi/2) - np.pi/4
    z = tip[2] - surface
    error = np.r_[p.xy - tip[:2], .017 - z]
    lateral = np.linalg.norm(error[:2])
    if stage == OPEN and width >= .099:
        stage = APPROACH
    if stage == APPROACH and z < .0219 and lateral < .0078 and abs(yaw) < .065:
        stage = CLOSE
    if stage == CLOSE and .035 <= width < .043 and p.closing_steps >= 24:
        stage = LIFT
    if stage == LIFT and width < .035:
        raise ValueError("夹爪已接近空夹目标，停止抬升")
    if stage == OPEN:
        error[2] = p.home_z - tip[2]
    elif stage == APPROACH and (lateral > .010 or abs(yaw) > .12) and z > .055:
        error[2] = max(error[2], .068-z)
    elif stage == LIFT:
        # Keep wrist travel available at the far corners of the yellow box.
        error[2] += .222
        error[:2] -= p.xy * .05 * np.clip((z-.095)/.105, 0, 1)
        yaw *= np.clip((.175-z)/.085, 0, 1)
        # Unwind a flexed wrist as the object clears the table. Avoid the
        # link5/flange clearance limit when J6 and J7 are both near their stops.
        yaw += np.clip((j6-.47)*.65, 0., .16)*np.clip((z-.045)/.085, 0., 1.)
    features = np.r_[error/.03, (tip-p.previous)/.005, yaw/.3]
    next_progress = Progress(p.xy, p.yaw, p.home_z, tip, stage, p.closing_steps + int(stage == CLOSE))
    return np.clip(features, -2, 2).astype(np.float32), next_progress


def ik(env, q, width, action, stage):
    """Damped measured-state IK. Its position target is sent without a Kv/Kp lead."""
    m, r = env.model, env.reference
    pos, rot = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, r, pos, rot, env.tip)
    jac = np.vstack((pos[:, env.dofs], rot[:, env.dofs]))
    tilt = np.cross(r.site_xmat[env.tip].reshape(3, 3)[:, 2], [0., 0., -1.])
    delta = np.r_[action[:3]*.021, tilt[:2]*.95, action[3]*.085]
    lo, hi = env.limits.copy()
    hi[5] = min(hi[5], .805+.50*max(0., 1.50-q[6]))
    if stage == LIFT:
        # Redistribute the task when a joint saturates. Give translation and
        # tilt higher priority than yaw rather than clipping the solution.
        jac[5] *= .04
        delta[5] *= .04
        free = np.ones(7, dtype=bool)
        dq = np.zeros(7)
        for _ in range(7):
            sub = jac[:, free]
            dq[free] = sub.T @ np.linalg.solve(sub @ sub.T + .0008*np.eye(6), delta-jac @ dq)
            clipped = np.clip(dq, np.maximum(-.053, lo+.006-q), np.minimum(.053, hi-.006-q))
            excess = np.abs(clipped-dq)
            if max(excess) < 1e-9:
                break
            axis = np.argmax(excess)
            dq[axis] = clipped[axis]
            free[axis] = False
            dq[free] = 0.
    else:
        dq = jac.T @ np.linalg.solve(jac @ jac.T + .00035*np.eye(6), delta)

    def limit(diff):
        return np.clip(q+np.clip(diff, -.053, .053), lo+.006, hi-.006)-q

    diff = limit(dq)
    height = r.site_xpos[env.tip, 2] - env.surface
    if height < .080 and jac[2, 1] < .1:
        raise ValueError("下探时 J2 高度雅可比异常")
    if height < .029 and action[2] < 0:
        # Use J2 for the last few mm. Distributing this small displacement over
        # J2–4 stalls against the measured breakaway friction. Keep the tool level.
        diff[0] = np.clip(jac[:2, 0] @ delta[:2] / (jac[:2, 0] @ jac[:2, 0]), -.02, .02)
        diff[1] = max(.01968-height, delta[2])/jac[2, 1]
        diff[2:4] = 0.
        if abs(np.linalg.det(jac[3:, 4:])) < .01:
            raise ValueError("腕部接近奇异位形")
        diff[4:] = np.linalg.solve(jac[3:, 4:], delta[3:]-jac[3:, :4] @ diff[:4])
        diff = limit(diff)
    if height < .080:
        # Lowest corners are 9 mm below the tip. Leave >10 mm for the
        # independent full-mesh swept-volume check in the ROS bridge.
        for _ in range(3):
            r.qpos[env.qa] = q+diff
            mujoco.mj_forward(m, r)
            axes = r.site_xmat[env.tip].reshape(3, 3)
            low = (r.site_xpos[env.tip, 2]-env.surface
                   - .0101*abs(axes[2, 0]) - (width/2+.0071)*abs(axes[2, 1]))
            if low > .0196:
                break
            diff[1] += (.01975-low)/jac[2, 1]
            diff = limit(diff)
    return q+diff


class MitStudent(StudentGuard):
    profile = PROFILE
    timed = policy_holds = mit = True
    max_steps = MAX_STEPS

    def __init__(self, actor, env=None):
        self.actor = actor
        self.env = env if env is not None else VerticalLift20Env(scene=D435_CUBE)
        self.env.joint_speed = 3.
        self.progress = None

    def predict(self, state, pose, *, previous_opening=None):
        env = self.env
        q, width = np.asarray(state.q), state.width
        if (np.shape(pose) != (7,) or q.shape != (7,) or not np.isfinite(np.r_[pose, q, width]).all()
                or abs(np.linalg.norm(pose[3:])-1.) > .01):
            raise ValueError("MIT Student 观测无效")
        ref = env.reference
        ref.qpos[env.qa] = q
        ref.qpos[env.fingers] = [width/2, -width/2]
        ref.joint("box_free").qpos[:] = pose
        mujoco.mj_forward(env.model, ref)
        tip = ref.site_xpos[env.tip].copy()
        axes = ref.site_xmat[env.tip].reshape(3, 3)
        self.features, self.pending = observation(self.progress, pose, tip, axes, width, env.surface, q[5])
        with torch.no_grad():
            motion = self.actor(torch.from_numpy(self.features)).numpy()
        if motion.shape != (4,) or not np.isfinite(motion).all():
            raise ValueError("MIT Student 动作无效")
        opening = .100 if self.pending.stage < CLOSE else .033
        action = np.r_[np.clip(motion, -1, 1), 20*opening-1]
        target = np.r_[ik(env, q, width, action, self.pending.stage), opening]
        ref.qpos[env.qa] = target[:7]
        mujoco.mj_forward(env.model, ref)
        return action, target, np.stack((tip, ref.site_xpos[env.tip]))

    def accept(self):
        # Preview, unacknowledged and stale commands must never advance the phase.
        self.progress = self.pending
