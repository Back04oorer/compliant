"""Offline separation residual evaluated on measured joint state only."""

from hashlib import sha256

import mujoco as mj
import numpy as np

from scripts.produce_retry import policy as parent
from sim.piper_fast_grasp.produce_side import NAMES

OUT = parent.OUT.with_name("produce_separation")
BASE = parent.OUT / "r16d.npz"
PIN = "5be395e6b33b9e5522e03489288f60e413ff4dd844bb4584c2f240111e168f52"
DIM = 13
OBS = 18
PRE = 12
SPAN = 5


def save(path, head):
    check_base()
    with np.load(BASE) as src:
        np.savez(path, **dict(src), separation=head)


def load(path):
    check_base()
    with np.load(BASE) as src, np.load(path) as cp:
        if set(cp) != set(src) | {"separation"} or any(
            not np.array_equal(cp[k], src[k]) for k in src
        ):
            raise ValueError("r16d layers changed")
        w = cp["separation"]
    if (
        w.shape
        not in (
            (OBS, DIM),
            (OBS, DIM + PRE),
            (len(NAMES), OBS, DIM + PRE),
            (len(NAMES), OBS, DIM + PRE + SPAN),
        )
        or not np.isfinite(w).all()
    ):
        raise ValueError("invalid release residual")
    if w.ndim == 3:
        if np.any(w[:, 9:, DIM : DIM + PRE]):
            raise ValueError("invalid earlier action inputs")
        if w.shape[-1] == DIM + PRE + SPAN and not np.array_equal(
            w[:, :, : DIM + PRE], load(OUT / "r17c.npz")
        ):
            raise ValueError("changed r17c prefix")
        return w
    if w.shape[1] > DIM and (
        np.any(w[9:, DIM:]) or not np.array_equal(w[:, :DIM], load(OUT / "r17.npz"))
    ):
        raise ValueError("changed frozen release policy")
    return w


def check_base():
    if sha256(BASE.read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected r16d")
    return parent.load(BASE)


class Separate:
    weights17 = None
    action17 = None

    def begin(self, lock, seed):
        super().begin(lock, seed)
        self.age17 = 0
        self.context17 = None
        self.before17 = None
        self.fruit17 = lock.name
        self.matrix17 = self.weights17
        if self.matrix17 is not None and self.matrix17.ndim == 3:
            self.matrix17 = self.matrix17[NAMES.index(lock.name)]

    def grasp_context(self):
        i = NAMES.index(self.fruit17)
        x, y = self.locked[0][:2]
        return [
            1.0,
            *np.eye(3)[i],
            (x + 0.41) / 0.15,
            (y + 0.015) / 0.15,
            np.sin(self.angle),
            np.cos(self.angle),
            float(bool(self.fresh)),
        ]

    def test_lift(self, name):
        yield from super().test_lift(name)
        # Modify only the swing network, after the unmodified probe.
        # Its new logits are never used on OPEN, PAUSE or a carry veto.
        if self.matrix17 is None or self.matrix17.shape[1] == DIM:
            return
        self.before17 = np.array(self.grasp_context(), np.float32)
        raw = (
            self.action17
            if self.action17 is not None and self.matrix17.shape[1] == DIM + PRE
            else self.before17 @ self.matrix17[:9, DIM : DIM + PRE]
        )
        z = np.tanh(np.asarray(raw, float))
        head = self.conditioned[NAMES.index(name)]
        head[3:7, 7] += 0.17 * z[:4]
        head[3:6, :7] += np.asarray([0.065, 0.115, 0.061])[:, None] * z[4:11]
        head[3:6, 6] += 0.16 * z[11]

    def activation(self):
        i = NAMES.index(self.fruit17)
        v = self.d.qvel[self.vel]
        # Encoders at the first full-open request. No contact, prop or
        # simulator velocity labels are used in the controller.
        self.context17 = np.array(
            [
                *self.grasp_context(),
                np.clip((self.aperture - [0.036, 0.030, 0.054][i]) / 0.010, -1.5, 1.5),
                np.clip((self.aperture - self.width) / 0.005, -1.5, 1.5),
                *np.clip(v / 2, -1.5, 1.5),
            ],
            np.float32,
        )
        raw = self.action17
        if self.matrix17 is not None:
            raw = self.context17 @ np.ascontiguousarray(self.matrix17[:, :DIM])
        self.z17 = None if raw is None else np.tanh(np.asarray(raw, float))
        self.span17 = None
        if self.matrix17 is not None and self.matrix17.shape[1] == DIM + PRE + SPAN:
            span = self.action17
            if span is None:
                span = self.context17 @ self.matrix17[:, DIM + PRE :]
            # Use the same observed re-lock bit as the previous network.
            self.span17 = self.context17[8] * np.tanh(np.asarray(span, float))
        self.axis17 = self.m.joint("gripper_joint1").id
        self.jac17 = np.empty((3, self.m.nv))

    def pd_target(self, phase, q, gap):
        if phase == "swing" and gap >= 0.084:
            if not self.age17:
                self.activation()
            self.age17 += 1
            if self.z17 is not None and self.age17 <= 21:
                z = self.z17
                pos = self.d.qpos[self.pos]
                v = self.d.qvel[self.vel]
                drive = (q - pos) * self.kp / self.kd
                mj.mj_jacSite(self.m, self.d, self.jac17, None, self.tip)
                # Sensitivity of spanwise hand velocity to each drive.
                span = self.d.xaxis[self.axis17] @ self.jac17[:, self.vel]
                direction = span / (np.linalg.norm(span) + 1e-6)
                t = self.age17 - 1
                early = np.exp(-(((t - 3) / 4.8) ** 2))
                late = np.exp(-(((t - 9) / 4.8) ** 2))
                delta = direction @ (self.prev_drive - v)
                drive += early * (
                    0.68 * z[0] * v + direction * (0.82 * z[1] + 1.35 * z[2] * delta)
                )
                drive += late * (
                    0.68 * z[3] * v + direction * (0.82 * z[4] + 1.35 * z[5] * delta)
                )
                drive += early * 0.85 * z[6:13]
                if self.span17 is not None:
                    u = self.span17
                    # Four learned transverse corrections plus velocity feedback.
                    pulse = np.exp(-(((t - np.array([1, 4, 7, 10])) / 3.2) ** 2))
                    drive += direction * (
                        0.72 * (pulse @ u[:4]) + 1.15 * early * delta * u[4]
                    )
                q = pos + drive * self.kd / self.kp
        return super().pd_target(phase, q, gap)
