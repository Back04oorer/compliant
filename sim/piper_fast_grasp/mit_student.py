"""Measured-state Student for a gravity-compensated, zero desired velocity MIT follower."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from .env import VerticalLift20Env
from .model import D435_CUBE, D435_20261214, URDF
from .student_guard import StudentChecks, TOPCAM_SCENE

PROFILE = "mit_sysid_121443_v5"
TOPCAM_STUDENT_SHA256 = "3dd867220152a9bf45f9b68d27d63f3660d44401d592f2de7e0ee3110deea72d"
CHECKPOINT = Path(__file__).resolve().parents[2]/"outputs/pose_student"/PROFILE/"student.pt"
FIT_SHA256 = "2efb0df2d593e1a4ae0e3a2dcd153e73159525c68af366ec91c1a5223385d0f3"
DEFAULT_HZ = 50
TRIAL_SECONDS = 9
MAX_STEPS = TRIAL_SECONDS*DEFAULT_HZ
FEATURES = 12
DEFAULT_SCENE = "d435-right-cube"
MIT_SCENES = {DEFAULT_SCENE: D435_CUBE, TOPCAM_SCENE: D435_20261214}
WIDE_SPAN = .30
# Pixel (319.5, 239.5) projected onto the reconstructed table (Z = 2 mm).
TOPCAM_TABLE_CENTER = (-.410, .018)
CENTERED_SPAN = (.20, .30)
TOPCAM_LIFT = "topcam-centered-v1"


def wide_workspace(env, *, centered=False):
    """Set the placement rectangle independently of the learned XY feature origin."""
    if env.scene_name != TOPCAM_SCENE or env.control_hz != 100:
        raise ValueError("扩展工作区仅用于 TopCam 100 Hz")
    if not hasattr(env, 'policy_center'):
        env.policy_center = env.layout_center.copy()
    env.layout_center = np.array(TOPCAM_TABLE_CENTER) if centered else env.policy_center.copy()
    env.layout_half_span = np.array(CENTERED_SPAN)/2 if centered else np.full(2, WIDE_SPAN/2)
    env.xy_min = env.layout_center - env.layout_half_span - .045
    env.xy_max = env.layout_center + env.layout_half_span + .045


def checked_hz(hz):
    if hz not in (DEFAULT_HZ, 100):
        raise ValueError("MIT Student supports 50 or 100 Hz")
    return int(hz)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def network():
    return nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 5))


def load(path=CHECKPOINT):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    scene_name = saved.get("scene_name", DEFAULT_SCENE)
    if scene_name not in MIT_SCENES:
        raise ValueError("未知 MIT 场景")
    if saved.get("gravity_compensated", scene_name == DEFAULT_SCENE) is not True:
        raise ValueError("MIT 策略需要机械臂重力补偿")
    if (saved["profile"], saved["fit_sha256"], saved["scene"], saved["urdf"]) != (
            PROFILE, FIT_SHA256, digest(MIT_SCENES[scene_name]), digest(URDF)):
        raise ValueError("MIT Student 权重与辨识、场景或 URDF 版本不符")
    actor = network()
    actor.scene_name = scene_name
    actor.control_hz = checked_hz(saved.get("control_hz", DEFAULT_HZ))
    # Wide training shares the closing lead with the pinned narrow Student.
    span = saved.get("workspace_m")
    actor.centered = span == CENTERED_SPAN
    if actor.centered and saved.get("workspace_center_m") != TOPCAM_TABLE_CENTER:
        raise ValueError("TopCam 20 × 30 cm 工作区中心不符")
    if span not in (None, WIDE_SPAN, CENTERED_SPAN):
        raise ValueError("未知 MIT 策略工作区")
    actor.wide = actor.centered or span == WIDE_SPAN
    actor.lift_feedback = saved.get("lift_feedback")
    if actor.lift_feedback is not None and (
            actor.lift_feedback != TOPCAM_LIFT or not actor.centered
            or scene_name != TOPCAM_SCENE or actor.control_hz != 100):
        raise ValueError("抬升反馈仅适用于 TopCam 20 × 30 cm 100 Hz")
    actor.fast_close = actor.wide or (scene_name == TOPCAM_SCENE and actor.control_hz == 100
                                     and digest(Path(path)) == TOPCAM_STUDENT_SHA256)
    actor.load_state_dict(saved["actor"])
    if not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise ValueError("MIT Student 权重无效")
    return actor.eval()


@dataclass(frozen=True)
class Progress:
    xy: np.ndarray
    yaw: float
    previous: np.ndarray
    min_height: float


def observation(progress, pose, tip, axes, width, surface, j6, control_hz=DEFAULT_HZ, center=None):
    """Feedback and history for a single continuous five-output policy."""
    if progress is None:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(pose[3:7], dtype=float))
        mat = rotation.reshape(3, 3)
        edge = mat[:, np.argmin(abs(mat[2]))]
        progress = Progress(pose[:2].copy(), np.arctan2(edge[1], edge[0]), tip, tip[2]-surface)
    p = progress
    yaw = p.yaw - np.arctan2(-axes[1, 0], -axes[0, 0])
    yaw = (yaw + np.pi/4) % (np.pi/2) - np.pi/4
    z = tip[2]-surface
    minimum = min(p.min_height, z)
    # Legacy checkpoints use a fixed origin, slightly offset from their layout center.
    xy = p.xy+.27 if center is None else p.xy-center
    # Preserve the original velocity feature (5 mm per 20 ms = 0.25 m/s).
    features = np.r_[(p.xy-tip[:2])/.03, (z-.02)/.06, (tip-p.previous)/(.25/control_hz), yaw/.3,
                     (width-.04)/.02, (minimum-.02)/.025, j6, xy/.05]
    return features.astype(np.float32), Progress(p.xy, p.yaw, tip, minimum)


def tip_kinematics(env):
    """Update the IK site and Jacobian inputs without running contact detection."""
    m, r, tip = env.model, env.reference, env.tip
    mujoco.mj_kinematics(m, r)
    mujoco.mj_comPos(m, r)
    mujoco.mj_local2Global(r, r.site_xpos[tip], r.site_xmat[tip], m.site_pos[tip], m.site_quat[tip],
                           m.site_bodyid[tip], m.site_sameframe[tip])


def lift_feedback(action, current, previous, surface, period):
    """Blend measured tip feedback into XYZ as the Student lifts. Return the IK tilt weight."""
    tip = current.previous
    rise = tip[2] - surface - current.min_height
    if previous is None or rise <= .035:
        return 1.
    t = min(1., (rise-.035)/.100)
    blend = t*t*(3.-2.*t)
    # The tilted camera loses the near edge at height. Bias the tip toward
    # the image interior there and shorten the reach at the far edge.
    x, y = current.xy
    dx = np.clip(-.385-x, -.038, .016)
    # Tip reference in base coordinates, including the measured tip-to-cube
    # offset and extra height to overcome the larger tracking lag at long reach.
    goal = np.array([x+dx, y, .254+.08*(-.36-x)])
    velocity = (tip-previous.previous)/period
    action[:3] += blend*(.9*(goal-tip) - .022*velocity - action[:3])
    return 1.-.9*blend


def ik(env, q, width, action, *, tilt_weight=1.):
    """Damped measured-state IK. Its position target is sent without a Kv/Kp lead."""
    m, r = env.model, env.reference
    pos, rot = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, r, pos, rot, env.tip)
    jac = np.vstack((pos[:, env.dofs], rot[:, env.dofs]))
    tilt = np.cross(r.site_xmat[env.tip].reshape(3, 3)[:, 2], [0., 0., -1.])
    delta = np.r_[action[:3], tilt[:2]*.95, action[3]]
    lo, hi = env.limits.copy()
    hi[5] = min(hi[5], .805+.50*max(0., 1.50-q[6]))
    if action[2] > 0:
        # At long reach the wrist runs out of travel while keeping the
        # fingers vertical. The lift profile prioritizes the tip position.
        jac[3:5] *= tilt_weight
        delta[3:5] *= tilt_weight
        # Redistribute the task when a joint saturates. Give translation and
        # tilt higher priority than yaw rather than clipping the solution.
        jac[5] *= .04
        delta[5] *= .04
        free = np.ones(7, dtype=bool)
        dq = np.zeros(7)
        for _ in range(7):
            sub = jac[:, free]
            dq[free] = sub.T @ np.linalg.solve(sub @ sub.T + .0008*np.eye(6), delta-jac @ dq)
            clipped = np.clip(dq, lo+.006-q, hi-.006-q)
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
        return np.clip(q+diff, lo+.006, hi-.006)-q

    diff = limit(dq)
    height = r.site_xpos[env.tip, 2] - env.surface
    # The TopCam home pose reverses J2's vertical direction. Preserve its sign in the solve.
    if height < .080 and abs(jac[2, 1]) < .1:
        raise ValueError("下探时 J2 高度雅可比异常")
    if height < .029 and action[2] < 0:
        # Use J2 for the last few mm. Distributing this small displacement over
        # J2–4 stalls against the measured breakaway friction. Keep the tool level.
        diff[0] = jac[:2, 0] @ delta[:2] / (jac[:2, 0] @ jac[:2, 0])
        diff[1] = max(.01968-height, delta[2])/jac[2, 1]
        diff[2:4] = 0.
        if abs(np.linalg.det(jac[3:, 4:])) < .01:
            raise ValueError("腕部接近奇异位形")
        diff[4:] = np.linalg.solve(jac[3:, 4:], delta[3:]-jac[3:, :4] @ diff[:4])
        diff = limit(diff)
    if height < .080:
        # Keep the trained IK's low-height correction for tilted fingers.
        for _ in range(3):
            r.qpos[env.qa] = q+diff
            tip_kinematics(env)
            axes = r.site_xmat[env.tip].reshape(3, 3)
            low = (r.site_xpos[env.tip, 2]-env.surface
                   - .0101*abs(axes[2, 0]) - (width/2+.0071)*abs(axes[2, 1]))
            if low > .0196:
                break
            diff[1] += (.01975-low)/jac[2, 1]
            diff = limit(diff)
    return q+diff


class MitStudent(StudentChecks):
    profile = PROFILE
    timed = policy_holds = mit = True
    max_steps = MAX_STEPS

    def __init__(self, actor, env=None):
        self.actor = actor
        self.control_hz = checked_hz(getattr(actor, 'control_hz', getattr(env, 'control_hz', DEFAULT_HZ)))
        if env is not None and env.control_hz != self.control_hz:
            raise ValueError("MIT 策略与仿真控制频率不一致")
        self.period = 1./self.control_hz
        self.max_steps = TRIAL_SECONDS*self.control_hz
        self.scene_name = getattr(actor, "scene_name", getattr(env, "scene_name", DEFAULT_SCENE))
        if env is not None and getattr(env, "scene_name", DEFAULT_SCENE) != self.scene_name:
            raise ValueError("MIT 策略与仿真场景不一致")
        self.env = env if env is not None else VerticalLift20Env(scene=MIT_SCENES[self.scene_name])
        if env is None:
            self.env.scene_name = self.scene_name
        self.fast_close = getattr(actor, "fast_close", False)
        self.env.control_hz = self.control_hz
        if getattr(actor, "wide", False):
            wide_workspace(self.env, centered=actor.centered)
        self.center = (None if self.scene_name == DEFAULT_SCENE
                       else getattr(self.env, 'policy_center', self.env.layout_center))
        self.progress = None

    def observe(self, state, pose):
        """Build inputs on the current feedback without advancing history or taking an action."""
        env = self.env
        q, width = np.asarray(state.q), state.width
        if (np.shape(pose) != (7,) or q.shape != (7,) or not np.isfinite(np.r_[pose, q, width]).all()
                or abs(np.linalg.norm(pose[3:])-1.) > .01):
            raise ValueError("MIT Student 观测无效")
        ref = env.reference
        ref.qpos[env.qa] = q
        ref.qpos[env.fingers] = [width/2, -width/2]
        ref.joint("box_free").qpos[:] = pose
        tip_kinematics(env)
        tip = ref.site_xpos[env.tip].copy()
        axes = ref.site_xmat[env.tip].reshape(3, 3)
        self.features, self.pending = observation(self.progress, pose, tip, axes, width, env.surface, q[5],
                                                  self.control_hz, self.center)
        return self.features

    def predict(self, state, pose, *, previous_opening=None):
        self.observe(state, pose)
        env = self.env
        ref, tip = env.reference, self.pending.previous
        q, width = np.asarray(state.q), state.width
        with torch.no_grad():
            motion = self.actor(torch.from_numpy(self.features)).numpy()
        if motion.shape != (5,) or not np.isfinite(motion).all():
            raise ValueError("MIT Student 动作无效")
        # XYZ is an offset in metres, yaw in radians. Only the jaw coordinate
        # maps to a normalized interval for the shared gripper protocol.
        action = motion.astype(float)
        tilt_weight = 1.
        if getattr(self.actor, "lift_feedback", None) == TOPCAM_LIFT:
            tilt_weight = lift_feedback(action, self.pending, self.progress, env.surface, self.period)
        if action[2] > 0 and width < .035:
            raise ValueError("夹爪已接近空夹目标，停止抬升")
        action[4] = np.clip(action[4], -1., 1.)
        opening = .05*(action[4]+1.)
        target = np.r_[ik(env, q, width, action, tilt_weight=tilt_weight), opening]
        ref.qpos[env.qa] = target[:7]
        tip_kinematics(env)
        return action, target, np.stack((tip, ref.site_xpos[env.tip]))

    def accept(self):
        # Only acknowledged samples update the velocity and height history.
        self.progress = self.pending
