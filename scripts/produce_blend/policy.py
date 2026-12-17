"""R15 offline coordination policy. The inherited arm, retry and limits stay intact."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.produce_flow.policy import features
from scripts.produce_sweep import policy as prior
from sim.piper_fast_grasp.produce_direct import Direct
from sim.piper_fast_grasp.produce_refeed import APPROACH
from sim.piper_fast_grasp.produce_side import NAMES, SPEED

OUT = Path("outputs/produce_blend")
BASE = prior.OUT / "r14c.npz"
PIN = "b0a206cc3d5c322802e1df8d04e14a49afcb5210df2adb60497208857c6aa270"
SCALE = np.array([0.55, 1.7, 1.7, 1.55, 1.55, 1.35, 2, 2, 2], np.float32)
GRIP = 7
REACH = 12
TOUCH = 10
FULL = GRIP + REACH + TOUCH
STROKE = 20
OPTIONS = FULL + STROKE + len(SCALE)
RELEASE = 11


def project(x, w):
    if w.shape[1] == OPTIONS + RELEASE:
        return np.concatenate([project(x, w[:, :OPTIONS]), x @ w[:, OPTIONS:]], axis=-1)
    if w.shape[1] != OPTIONS:
        return x @ w
    # A quadratic logit learned by categorical PPO. Its sign selects only
    # the pickup. Both branches use the same newly trained throw.
    score = np.sum(x * (x @ w[:, FULL + STROKE :]), axis=-1, keepdims=True)
    return np.concatenate([x @ w[:, : FULL + STROKE], score], axis=-1)


def check_base():
    if sha256(BASE.read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected r14c")
    return prior.load(BASE)


def save(path, matrix):
    check_base()
    with np.load(BASE) as src:
        np.savez(path, blend=matrix, **dict(src))


def load(path):
    check_base()
    with np.load(BASE) as base, np.load(path) as f:
        if set(f.files) != set(base.files) | {"blend"} or any(
            not np.array_equal(f[k], base[k]) for k in base.files
        ):
            raise ValueError("changed base")
        w = f["blend"]
    if (
        w.ndim != 2
        or w.shape[0] != len(SCALE)
        or w.shape[1]
        not in (
            GRIP,
            REACH,
            GRIP + REACH,
            FULL,
            STROKE,
            FULL + STROKE,
            OPTIONS,
            OPTIONS + RELEASE,
        )
        or not np.isfinite(w).all()
    ):
        raise ValueError("invalid coordination weights")
    return w


class Grip:
    # Only training workers supply latent actions. FP inference recomputes them
    # from the pose reported to the controller at acquisition.
    blend_weights = None
    blend_action = None

    def begin(self, selection, seed):
        super().begin(selection, seed)
        raw = self.blend_action
        if self.blend_weights is not None:
            xyz, yaw = selection.track.xyza()
            raw = project(
                features(selection.name, [*xyz[:2], yaw], self.resume is not None),
                self.blend_weights,
            )
        self.outgoing = None
        if raw is not None and len(raw) == FULL + STROKE + 1 + RELEASE:
            self.outgoing = np.tanh(np.asarray(raw[-RELEASE:], float))
            raw = raw[:-RELEASE]
        if raw is not None and len(raw) == FULL + STROKE + 1:
            raw = raw[:-1] if raw[-1] > 0 else raw[FULL:-1]
        self.stroke = None
        if raw is not None and len(raw) in (STROKE, FULL + STROKE):
            self.stroke = np.tanh(np.asarray(raw[-STROKE:], float))
            raw = raw[:-STROKE] if len(raw) > STROKE else None
        self.latent = None if raw is None else np.tanh(np.asarray(raw, dtype=float))
        self.touch = (
            self.latent[GRIP + REACH :]
            if self.latent is not None and len(self.latent) >= FULL
            else None
        )
        self.new_grip = self.latent is not None and len(self.latent) != REACH
        if not self.new_grip:
            return
        z = self.latent
        self.early = True
        # The inherited close controller still issues PRESS, LIFT or PAUSE.
        # Start with no alterations to its logits, and learn feedback gains.
        self.s14[3:7] = z[3:7]
        self.s14[7:9] = 0
        self.free = 0.013 + 0.013 * z[0]
        self.last_mm = 0.005 + 0.009 * z[1]
        self.level = 0.095 + 0.05 * z[2]
        if self.touch is not None:
            a = self.touch
            self.free *= 0.62 + 0.46 * a[0]
            self.last_mm *= 0.66 + 0.55 * a[1]
            self.s14[3:7] = np.clip(0.42 * z[3:7] + 0.8 * a[2:6], -1, 1)
            self.prev_height = None
            self.fall = 0.0
            if not hasattr(self, "soles"):
                self.soles = []
                for name in ("gripper_link1", "gripper_link2"):
                    g = self.m.geom(name).id
                    mesh = self.m.geom_dataid[g]
                    v = self.m.mesh_vertadr[mesh]
                    self.soles.append(
                        (
                            g,
                            self.m.mesh_vert[v : v + self.m.mesh_vertnum[mesh]].astype(
                                float
                            ),
                        )
                    )

    def motion_steps(self, name):
        for phase, q, gap in super().motion_steps(name):
            if (
                self.new_grip
                and phase in ("approach", "transfer", "descend", "close")
                and gap > 0.018
            ):
                # Continuous aperture conditioned on measured height. Keep full
                # closure, release and the original jaw actuator dynamics intact.
                h = self.tip_z
                f = self.level**4 / (self.level**4 + h**4)
                gap = APPROACH[name] - self.free - self.last_mm * f
                gap = float(np.clip(gap, 0.019, APPROACH[name]))
            yield phase, q, gap


class Blend(Grip):
    def test_lift(self, name):
        if self.stroke is not None:
            self.s14 = self.unpooled.copy()
        yield from super().test_lift(name)
        if self.stroke is not None:
            # Pool the early motor logits by axis, then learn direction
            # corrections. This changes the action distribution before the
            # first swing command. It never edits the measured trajectory.
            z = self.stroke
            motor = self.conditioned[NAMES.index(name), :4, :7]
            gain = (0.56 + 0.42 * z[:2])[[0, 0, 0, 0, 1, 1, 1]]
            motor += gain * (motor.mean(0) - motor)
            motor[:2] += 0.125 * z[2:9]
            motor[2:] += 0.145 * z[9:16]
            mean = 0.5 * (self.s14[12:19] + self.s14[19:26])
            for j in (12, 19):
                self.s14[j : j + 7] += (0.49 + 0.48 * z[16]) * (
                    mean - self.s14[j : j + 7]
                )
            self.s14[9:11] = np.clip(self.s14[9:11] + 0.55 * z[17:19], -1, 1)
            self.s14[33:35] = np.clip(self.s14[33:35] + 0.65 * z[19], -1, 1)
            if self.outgoing is not None:
                self.conditioned[NAMES.index(name), 4:7, 7] += 0.18 * self.outgoing[10]
                self.after_ticks = 0

    def begin(self, selection, seed):
        super().begin(selection, seed)
        if self.stroke is not None:
            self.unpooled = self.s14.copy()
        self.bridge = (
            None
            if self.latent is None or len(self.latent) == GRIP
            else (
                self.latent
                if len(self.latent) == REACH
                else self.latent[GRIP : GRIP + REACH]
            )
        )
        self.reach_age = 0

    def reach_commands(self, name, phase):
        if self.bridge is None or self.prev_phase == "reopen":
            yield from super().reach_commands(name, phase)
            return
        z = self.bridge
        self.reach_age = 0
        self.prompt = phase
        for prompt, q, gap in super().reach_commands(name, phase):
            self.reach_age += 1
            self.prompt = prompt
            yield prompt, q, gap
            error = self.high - self.d.site_xpos[self.tip]
            dist = np.linalg.norm(error)
            speed = np.max(abs(self.d.qvel[self.vel]))
            # Eligibility of the two joint-action experts. Neither expert
            # supplies a waypoint, and both see the actual encoder state.
            if self.touch is None:
                radius, rate = 0.049 + 0.030 * z[0], 2.0 + 0.8 * z[1]
            else:
                radius = 0.041 + 0.013 * z[0] + 0.017 * self.touch[6]
                rate = 1.68 + 0.33 * z[1] + 0.28 * self.touch[7]
            if dist < radius and speed < rate:
                return

    def pick_throw(self, name, params):
        for i, (phase, q, gap) in enumerate(super().pick_throw(name, params)):
            self.down_age = i
            if self.bridge is not None and phase == "descend" and i < 15:
                z = self.bridge
                a, _ = Direct.act(
                    self,
                    name,
                    self.prompt,
                    (self.reach_age + i) % 45,
                    self.high,
                    self.angle,
                )
                xy = np.linalg.norm(self.high[:2] - self.d.site_xpos[self.tip, :2])
                logits = (2.5 + 3.5 * z[2] + 30 * z[3] * xy - i) / (1.9 + 1.1 * z[4])
                alpha = (1 - i / 15) ** 2 / (1 + np.exp(-np.clip(logits, -18, 18)))
                q = q + alpha * (a - q)
            yield phase, q, gap

    def pd_target(self, phase, q, gap):
        if self.outgoing is not None and phase == "swing" and gap >= 0.084:
            z = self.outgoing
            i = self.after_ticks
            self.after_ticks += 1
            pos = self.d.qpos[self.pos]
            # Correct the seven drives during separation. The time basis
            # vanishes before the end of the inherited follow-through.
            g = np.exp(-(((i - 6) / 6.8) ** 2))
            drive = (q - pos) * self.kp / self.kd
            drive *= 1 + g * 0.28 * z[7]
            drive += g * (
                0.46 * z[:7]
                + 0.21 * z[8] * (self.prev_drive - drive)
                + 0.15 * z[9] * (drive - self.d.qvel[self.vel])
            )
            q = pos + drive * self.kd / self.kp
        z = self.bridge
        if z is not None and phase in ("approach", "transfer", "descend"):
            pos = self.d.qpos[self.pos]
            drive = (q - pos) * self.kp / self.kd
            if phase == "descend":
                u = np.exp(-((self.down_age / 8) ** 2))
                drive += u * (
                    0.13 * z[5] * drive + 0.16 * z[6] * (drive - self.d.qvel[self.vel])
                )
                drive[4:] += u * (0.18 * z[7]) * (self.prev_drive[4:] - drive[4:])
                cap = (0.62 + 0.12 * (1 - u)) * SPEED[:3]
                drive[:3] = np.clip(drive[:3], -cap, cap)
            else:
                # A learned soft start plus wrist-specific action memory.
                dt = self.reach_age
                strength = (0.53 + 0.45 * z[8]) * np.exp(
                    -(((dt - 1) / (4.0 + 2.7 * z[9])) ** 2)
                )
                drive += strength * (self.prev_drive - drive)
                drive[4:] += (0.17 + 0.16 * z[10]) * (self.prev_drive[4:] - drive[4:])
                drive[:4] *= 1 + 0.06 * z[11]
            q = pos + drive * self.kd / self.kp
        if self.touch is not None:
            if phase in ("descend", "close") and self.tip_z < 0.085:
                # FK from the actual jaw encoders, measured in mm above
                # the calibrated surface. No simulator contact information.
                h = (
                    1000
                    * min(
                        self.d.geom_xpos[i, 2] + (v @ self.d.geom_xmat[i, 6:]).min()
                        for i, v in self.soles
                    )
                    - 4.5
                )
                if self.prev_height is not None:
                    self.fall = 0.55 * (self.prev_height - h) + 0.45 * self.fall
                    stopping = (2.5 + 0.55 * self.touch[8]) * max(self.fall, 0.0)
                    ratio = np.clip(
                        (h - stopping - 1.5) / (5.0 + 2.0 * self.touch[9]), 0.0, 1.0
                    )
                    pos = self.d.qpos[self.pos]
                    q = pos + ratio * (q - pos)
                self.prev_height = h
            else:
                self.prev_height = None
                self.fall = 0.0
        return super().pd_target(phase, q, gap)
