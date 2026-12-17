"""Offline PPO for recovery after the unchanged carry network chooses OPEN."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.produce_blend import policy as base
from scripts.produce_flow.policy import features
from scripts.produce_wrist.bounds import inside
from sim.piper_fast_grasp.produce_direct import Direct
from sim.piper_fast_grasp.produce_probe import CLEAR, LIFT, PICK, VIEW, Probe
from sim.piper_fast_grasp.produce_recovery import HALF

OUT = Path("outputs/produce_retry")
BASE = base.OUT / "r15c.npz"
PIN = "688346ce3caf5d1c0d27d0521bb5101e5f537dcd1cd7dda589e9b3a2c595a7d5"
DIM = 14
ADAPT = 10
VIEW_DIM = 12
RETURN_DIM = 7


def check_base():
    if sha256(BASE.read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected r15c")
    return base.load(BASE)


def save(path, head):
    check_base()
    with np.load(BASE) as src:
        np.savez(path, **dict(src), recover=head)


def load(path):
    check_base()
    with np.load(path) as trial, np.load(BASE) as src:
        if set(trial.files) != set(src.files) | {"recover"} or any(
            not np.array_equal(src[k], trial[k]) for k in src.files
        ):
            raise ValueError("r15c weights changed")
        w = trial["recover"]
    if (
        w.shape
        not in (
            (9, DIM),
            (9, DIM + ADAPT),
            (9, DIM + VIEW_DIM),
            (9, DIM + VIEW_DIM + RETURN_DIM),
            (9, DIM + VIEW_DIM + RETURN_DIM + base.RELEASE),
        )
        or not np.isfinite(w).all()
    ):
        raise ValueError("invalid recovery head")
    return w


class Recovery:
    recovery_action = None
    recovery_weights = None

    def begin(self, selection, seed):
        super().begin(selection, seed)
        raw = self.recovery_action
        if self.recovery_weights is not None:
            xyz, yaw = selection.track.xyza()
            raw = (
                features(selection.name, [*xyz[:2], yaw], self.resume is not None)
                @ self.recovery_weights
            )
        self.retry_z = None if raw is None else np.tanh(np.asarray(raw, float))
        self.adapt = (
            self.retry_z[DIM:]
            if self.retry_z is not None and len(self.retry_z) > DIM
            else None
        )
        self.delayed = self.adapt is not None and len(self.adapt) >= VIEW_DIM
        self.reentry = (
            self.adapt[VIEW_DIM:]
            if self.delayed and len(self.adapt) > VIEW_DIM
            else None
        )
        self.retarget = False
        self.release_after_retry = None
        if self.reentry is not None and len(self.reentry) > RETURN_DIM:
            self.release_after_retry = np.clip(
                self.outgoing + 0.84 * self.reentry[RETURN_DIM:], -1.0, 1.0
            )

    def motion_steps(self, name):
        if self.retry_z is None:
            yield from super().motion_steps(name)
            return
        # The base generator yields reopen only after a real test lift and
        # PPO's OPEN decision. Replace just that motor option, leaving the
        # entire first attempt and the learned carry decision unchanged.
        while self.ticks < 900:
            for row in super().motion_steps(name):
                if row[0] == "reopen":
                    break
                yield row
            else:
                return
            lock = yield from self.recover(name)
            if lock is None:
                return
            if self.choose(name, VIEW, lock) != PICK:
                self.stop("pause")
                return
            delta = lock.track.pose[:2, 3] - self.locked[0][:2]
            self.proximity = 1 / (1 + (np.linalg.norm(delta) / 0.051) ** 4)
            self.fresh.append(lock.track.pose[:2, 3].tolist())
            self.resume = self.d.qpos[self.pos].copy()
            active = self.steps
            # Same re-lock as Probe. Rebuild the wrist and grasp heads from
            # the new observation without resetting the carry history or clock.
            super(Probe, self).begin(lock, [*self.d.ctrl[:7], self.width])
            self.steps = active
            self.retarget = True
            if self.release_after_retry is not None:
                self.outgoing = self.release_after_retry
            if self.adapt is not None:
                self.angle += (
                    self.proximity
                    * (0.19 if self.reentry is None else 0.06)
                    * self.adapt[8]
                )
        self.stop("expired")

    def recover(self, name):
        if self.choose(name, CLEAR) != LIFT:
            self.stop("pause")
            return
        z = self.retry_z
        self.retarget = False
        req = None
        scanning = False
        goal = self.d.site_xpos[self.tip].copy()
        goal[:2] += 0.030 * z[0:2]
        goal[2] = 0.090 + 0.034 * z[2]
        opening = 0.046 + 0.015 * z[3]
        if self.adapt is not None:
            opening += 0.009 + 0.009 * self.adapt[0]
            goal[2] += 0.010 + 0.019 * self.adapt[1]
        if self.delayed:
            # Expose only images from the opening hand. Start a new request
            # after some jaw travel, while moving, without accepting stale frames.
            start = self.aperture
            trigger = start + (0.076 - start) * (0.43 + 0.29 * self.adapt[10])
            goal[2] += 0.013
            goal[:2] += (self.high[:2] - goal[:2]) * (0.65 + 0.35 * self.adapt[11])
        if self.reentry is not None:
            v = self.reentry
            opening = 0.063 + 0.008 * v[0]
            trigger = start + (0.076 - start) * (0.56 + 0.20 * v[1])
            goal[2] = 0.131 + 0.022 * v[2] + 0.3 * (goal[2] - 0.11)
            goal[:2] += 0.62 * (self.high[:2] - goal[:2])
        for i in range(120):
            if self.ticks >= 900:
                break
            if not scanning and (not self.delayed or self.aperture >= trigger):
                self.vision.reset()
                req = getattr(self.vision, "request", None)
                scanning = True
            q, _ = Direct.act(self, name, "approach", min(36, i), goal, self.angle)
            yield ("observe" if scanning else "reopen"), q, 0.084
            if not scanning:
                continue
            if req is not None and req.invalid:
                break
            # FreshView requires three current stable detections. The opening
            # level selects when to transfer, never whether to retry or throw.
            if self.aperture < opening:
                continue
            if req is not None and req.get(name) is None:
                continue
            lock = self.vision.lock(name)
            if lock is not None:
                if inside(*self.xy_yaw(lock), self.center, HALF) and np.isfinite(
                    lock.dz
                ):
                    return lock
                break
        self.stop("no_target")
        return None

    def reach_commands(self, name, phase):
        if not self.retarget:
            yield from super().reach_commands(name, phase)
            return
        # Change the observation of the feedback network, not any arm state.
        saved = self.high.copy()
        self.high[2] = 0.136 + 0.031 * self.retry_z[4] + 0.35 * (saved[2] - 0.171)
        if self.adapt is not None:
            self.high[2] += self.proximity * (0.022 + 0.021 * self.adapt[2])
        if self.reentry is not None:
            self.high[2] += (saved[2] - self.high[2]) * (0.50 + 0.40 * self.reentry[3])
        try:
            for tag, q, _ in super().reach_commands(name, phase):
                yield tag, q, 0.084
        finally:
            self.high[:] = saved

    def pick_params(self, name):
        params = super().pick_params(name)
        if self.retarget and self.adapt is not None:
            # A learned offset in the mesh frame. A second miss exposes
            # the head to an additional term, with no prescribed direction.
            v = self.adapt
            history = np.tanh(len(self.fresh) - 1.0)
            delta = v[3:5] + 0.65 * history * v[5:7]
            params[:2] = (
                np.asarray(params[:2])
                + self.proximity * (0.019 if self.reentry is None else 0.008) * delta
            )
            params[2] += self.proximity * 0.003 * v[7]
            if self.reentry is not None:
                params[2] += self.proximity * (0.004 * self.reentry[4] - 0.002)
        return params

    def pick_throw(self, name, params):
        stream = super().pick_throw(name, params)
        if not self.retarget:
            yield from stream
            return
        z = self.retry_z
        # The descent head receives the actual clearance and elapsed phase.
        # Evaluate the later features for a low re-entry. No physics step
        # or sensor sample is skipped.
        offset = int(np.clip(round((0.171 - self.tip_z) * 118 + 3 * z[5]), 0, 12))
        if self.adapt is not None:
            offset = int(
                np.clip(round(offset + self.proximity * (5 * self.adapt[9] - 2)), 0, 12)
            )
        if self.reentry is not None:
            offset = round(offset * (0.3 + 0.28 * self.reentry[5]))
        for i, (phase, q, gap) in enumerate(stream):
            if phase == "descend" and i < offset:
                continue
            yield phase, q, gap

    def pd_target(self, phase, q, gap):
        z = self.retry_z
        if self.delayed and phase == "reopen":
            phase = "observe"
        if z is not None and (
            phase == "observe"
            or (self.retarget and phase in ("approach", "transfer", "descend"))
        ):
            pos = self.d.qpos[self.pos]
            drive = (q - pos) * self.kp / self.kd
            if phase == "observe":
                gain = 0.36 + 0.23 * z[6]
                memory = 0.48 + 0.34 * z[7]
                drive *= gain
                drive[4:] *= 1 + 0.4 * z[8]
                drive += memory * (self.prev_drive - drive)
            elif phase == "descend":
                drive *= 1 + 0.10 * z[9]
                if self.reentry is not None:
                    drive *= 1 + self.proximity * (0.015 + 0.08 * self.reentry[6])
                drive += (0.08 + 0.07 * z[10]) * (self.prev_drive - drive)
            else:
                drive *= 0.72 + 0.23 * z[11]
                drive[4:] *= 1 + 0.25 * z[12]
                drive += (0.18 + 0.16 * z[13]) * (self.prev_drive - drive)
            q = pos + drive * self.kd / self.kp
        return super().pd_target(phase, q, gap)
