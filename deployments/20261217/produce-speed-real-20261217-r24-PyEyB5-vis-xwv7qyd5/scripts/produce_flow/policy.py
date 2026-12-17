"""R13. Offline joint and gripper residuals over the pinned 100 Hz R12 actor."""

from pathlib import Path

import numpy as np

from scripts.produce_smooth.policy import NAMES, Actor, context
from sim.piper_fast_grasp.produce_probe import Probe
from sim.piper_fast_grasp.produce_side_limits import check_speed

OUT = Path("outputs/produce_flow")
DIM = 26
AXIS_GROUP = np.array([0, 0, 0, 0, 1, 1, 1])


def load_head(path):
    from hashlib import sha256

    from scripts.produce_smooth.runtime import OUT as BASE
    from scripts.produce_smooth.runtime import PIN

    base = BASE / "r12.npz"
    if sha256(base.read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected R12")
    with np.load(path) as cp, np.load(base) as old:
        if set(cp.files) != set(old.files) | {"flow"} or any(
            not np.array_equal(old[k], cp[k]) for k in old.files
        ):
            raise ValueError("R12 layers changed")
        w = cp["flow"]
        if (
            w.shape not in ((9, DIM), (9, DIM - 2), (9, DIM - 1), (9, DIM + 1))
            or not np.isfinite(w).all()
        ):
            raise ValueError("invalid R13")
        return w


def features(name, pose, transfer):
    x = context(name, pose, transfer)
    x[-3:] *= 3
    return x


class Continuous:
    """One latent action per acquisition. Only encoder and policy data enter control."""

    flow_action = None
    flow_weights = None

    def begin(self, selection, seed):
        super().begin(selection, seed)
        a = self.flow_action
        if self.flow_weights is not None:
            xyz, yaw = selection.track.xyza()
            a = (
                features(selection.name, [*xyz[:2], yaw], self.resume is not None)
                @ self.flow_weights
            )
        self.after_open = None
        if a is not None and len(a) == DIM + 1:
            self.after_open = np.tanh(np.asarray(a[-3:], dtype=float))
            # Restore the unused column only for consistent legacy indexing.
            a = np.insert(a[:-3], 21, 0.0)
        self.preclose = a is not None and len(a) == DIM
        if a is not None and not self.preclose:
            if len(a) not in (DIM - 2, DIM - 1):
                raise ValueError("invalid R13 action")
            # Remove the entire preclose head in the validated ablation.
            a = np.pad(a, (2, 0))
        self.flow13 = None if a is None else np.tanh(np.asarray(a, dtype=float))
        self.last_clock = None
        self.last_rate = np.zeros(7)
        self.brake_ticks = Probe.brake_ticks if a is None else 0
        if a is not None:
            z = self.flow13
            self.dt_gain = (0.16 + 0.15 * z[4:6])[AXIS_GROUP]
            self.probe_filter = (0.22 + 0.18 * z[6:8])[AXIS_GROUP]
            self.force_gain = (0.025 + 0.07 * z[24:26])[AXIS_GROUP]

    def velocity_input(self, current, previous):
        # Always run the unchanged independent R12 raw + legacy prediction checks first.
        estimate = super().velocity_input(current, previous)
        if self.flow13 is None:
            return estimate
        stamp = getattr(self, "sample_stamp", None)
        dt = (
            0.01
            if self.last_clock is None or stamp is None
            else stamp - self.last_clock
        )
        self.last_clock = stamp
        if dt > 0:
            rate = (current - previous) * (0.01 / max(0.005, dt))
            trend = 0.62 * rate + 0.38 * self.last_rate
            self.last_rate = rate
        else:
            # Duplicate feedback must not advance the velocity history.
            trend = self.last_rate
        # Retain the validated contact approach and build rate history
        # before enabling the learned correction on the lift and throw.
        if self.prev_phase not in ("probe", "swing"):
            return estimate
        gain = 2 * self.dt_gain
        alt = current + np.clip(0.55 * trend, -0.6, 0.6)
        out = estimate + gain * (alt - estimate)
        out = np.where((abs(current) > 3.6) & (abs(out) < abs(current)), current, out)
        if not self.diagnostics:
            check_speed(out, "r13 估计")
        return out

    def motion_steps(self, name):
        if not self.preclose:
            yield from super().motion_steps(name)
            return
        z = self.flow13
        # The learned aperture reduction takes out free travel. Never override
        # a close, release or recovery request from the base grip policy.
        amount = 0.010 + 0.009 * z[0]
        slope = 1.25 + 0.7 * z[1]
        down = 0
        for phase, q, gap in super().motion_steps(name):
            if phase == "descend":
                down += 1
            elif phase != "close":
                down = 0
            if down and phase in ("descend", "close") and gap > 0.018:
                gap = max(0.018, gap - amount * min(1.0, down / 23.0) ** slope)
            yield phase, q, gap

    def test_lift(self, name):
        if self.flow13 is not None:
            # LowArc rebuilds conditioned on each fresh lock including a retry.
            # The temporal basis carries learned action offsets, not target poses.
            z = self.flow13
            idx = NAMES.index(name)
            head = self.conditioned[idx]
            head[:3, :7] += 0.074 * z[8:15]
            head[3:7, :7] += 0.085 * z[15:22]
            head[3:7, 7] += 0.26 * z[22]
            self.open_ticks = 0
            self.swing_index13 = 0
        yield from super().test_lift(name)
        if self.flow13 is not None and len(self.flow13) == DIM + 1:
            # Two extra sensor readings before the existing PPO carry decision.
            # Keep a learned fraction of the last applied drive while lifting.
            gain = 0.78 + 0.40 * self.flow13[-1]
            delta = self.prev_drive * self.kd / self.kp
            for _ in range(2):
                yield "probe", self.d.qpos[self.pos] + gain * delta, 0.018

    def pd_target(self, phase, q, gap):
        if self.flow13 is not None and phase in ("probe", "swing"):
            z = self.flow13
            pos = self.d.qpos[self.pos]
            drive = (q - pos) * self.kp / self.kd
            if phase == "probe":
                drive *= 1 + 0.12 * z[3]
                drive += self.probe_filter * (self.prev_drive - drive)
            else:
                # Carry the last applied lead into the swing. The inherited
                # effort, reserve, braking and speed constraints still apply.
                memory = (0.33 + 0.28 * z[2]) * np.exp(-self.swing_index13 / 6.0)
                self.swing_index13 += 1
                drive += self.force_gain * drive
                drive += memory * (self.prev_drive - drive)
                if self.after_open is not None and gap >= 0.084:
                    # SmoothArc has already latched its follow gain. Apply the
                    # learned release residual on each outgoing action instead.
                    self.open_ticks += 1
                    u = min(1.0, self.open_ticks / 6.0)
                    drive *= 1.0 - 0.48 * u * self.after_open[:2][AXIS_GROUP]
                    drive[3] *= 1.0 - 0.35 * u * self.after_open[2]
            q = pos + drive * self.kd / self.kp
        return super().pd_target(phase, q, gap)


class FlowActor(Continuous, Actor):
    pass
