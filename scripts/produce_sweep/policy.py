"""R14 MuJoCo-only policy. PPO samples feedback parameters for an entire pickup."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.produce_flow import policy as parent
from sim.piper_fast_grasp.produce_probe import CLOSING, LIFT, PRESS

OUT = Path("outputs/produce_sweep")
BASE = parent.OUT / "r13.npz"
PIN = "74623278b2cc29f7d765be1b7d1be66aee47c77070e5788cd7c8afc2e091935a"
DIM = 38


def load(path=None):
    if sha256(BASE.read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected R13")
    parent.load_head(BASE)
    with np.load(BASE) as src:
        old = dict(src)
    if path is None:
        return old
    with np.load(path) as f:
        if set(f.files) != set(old) | {"sweep"} or any(
            not np.array_equal(old[k], f[k]) for k in old
        ):
            raise ValueError("changed inherited layers")
        w = f["sweep"]
    if w.shape not in ((9, DIM), (9, DIM + 1)) or not np.isfinite(w).all():
        raise ValueError("invalid R14")
    return w


def pack(dest, head):
    np.savez(dest, sweep=head, **load())


class Sweep:
    sweep_action = None
    sweep_weights = None

    def begin(self, selection, seed):
        super().begin(selection, seed)
        raw = self.sweep_action
        if self.sweep_weights is not None:
            xyz, yaw = selection.track.xyza()
            raw = (
                parent.features(
                    selection.name, [*xyz[:2], yaw], self.resume is not None
                )
                @ self.sweep_weights
            )
        self.s14 = None if raw is None else np.tanh(np.asarray(raw[:DIM], float))
        # Categorical PPO chooses a grip option at lock time. The seven-axis
        # throw feedback is shared. Neither option chooses whether to retry.
        self.early = raw is not None and (len(raw) == DIM or raw[DIM] > 0)
        self.pressing = 0
        self.close_calls = 0

    def choose(self, name, stage, view=None):
        if not self.early or stage != CLOSING:
            return super().choose(name, stage, view)
        # Only PRESS vs LIFT is fine-tuned. Carried/empty, vision-based retry
        # and the independent pre-swing veto stay on their validated paths.
        self.close_calls += 1
        z = self.s14
        x = self.features(name, stage, view)
        b = self.policy.weights["b2"]
        orig = b[LIFT]
        try:
            b[LIFT] = orig + 2.0 * z[3] + z[4] * x[10] + z[5] * x[13] + z[6] * x[9]
            action = super().choose(name, stage, view)
        finally:
            b[LIFT] = orig
        self.pressing = 9 if action == PRESS else 0
        return action

    def motion_steps(self, name):
        if not self.early:
            yield from super().motion_steps(name)
            return
        z = self.s14
        # Free travel before contact. Full squeeze still comes from the
        # original encoder-height controller, never from a timed shortcut.
        travel = 0.012 + 0.011 * z[0]
        power = 1.35 + 0.8 * z[1]
        down = 0
        for phase, q, gap in super().motion_steps(name):
            if phase == "close" and self.pressing:
                self.pressing -= 1
                # Consume the inherited repeated PRESS requests without
                # publishing duplicates. Re-evaluate on every second tick.
                if self.pressing < 7:
                    continue
            if phase == "descend":
                down += 1
            elif phase != "close":
                down = 0
            if phase in ("descend", "close") and gap > 0.018 and down:
                gap = max(0.018, gap - travel * min(1, down / (23 + 6 * z[2])) ** power)
            yield phase, q, gap

    def test_lift(self, name):
        self.age14 = 0
        self.open14 = 0
        yield from super().test_lift(name)

    def pd_target(self, phase, q, gap):
        z = self.s14
        if z is not None and (phase == "swing" or (self.early and phase == "probe")):
            pos = self.d.qpos[self.pos]
            drive = (q - pos) * self.kp / self.kd
            if phase == "probe":
                drive += 0.08 * z[7] * drive + 0.05 * z[8] * (
                    drive - self.d.qvel[self.vel]
                )
            else:
                i = self.age14
                self.age14 += 1
                # Smooth time features, not poses. Seven signed action
                # corrections in each basis, feedback from the applied lead.
                u = np.exp(-(((i - 9.0) / 10) ** 2))
                v = np.exp(-(((i - 23.0) / 10) ** 2))
                l = np.exp(-(((i - 36.0) / 9) ** 2))
                drive *= (
                    1
                    + (-0.21 + 0.28 * z[9]) * u
                    + (0.035 + 0.20 * z[10]) * v
                    + 0.09 * z[11] * l
                )
                drive += 0.34 * u * z[12:19] + 0.36 * v * z[19:26] + 0.16 * l * z[26:33]
                memory = (0.15 + 0.13 * z[33]) * u + (0.13 + 0.12 * z[34]) * v
                if gap >= 0.084:
                    self.open14 += 1
                    h = min(1.0, self.open14 / 10.0)
                    drive *= 1 + h * 0.16 * z[35]
                    memory += h * (0.17 + 0.15 * z[36])
                drive += memory * (self.prev_drive - drive)
                drive += (0.035 * z[37] * v) * (drive - self.d.qvel[self.vel])
            q = pos + drive * self.kd / self.kp
        return super().pd_target(phase, q, gap)
