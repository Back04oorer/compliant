"""Read substep contacts without supplying any of them to an actor."""

import json
from unittest.mock import patch

import numpy as np

from scripts.produce_retry import bench as b
from scripts.produce_retry import policy as r
from scripts.produce_side.bench import FINGERS, Table

from .policy import BASE as PARENT
from .policy import OUT


def write(name, obj):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(obj, indent=1, allow_nan=False, default=lambda x: x.tolist())
    )


def dataset(group):
    rows = json.loads((r.OUT / f"{group}_r16d.json").read_text())
    jobs = b.suite(group)
    assert [j[0] for j in jobs] == [row["seed"] for row in rows]
    x, p, z = b.actions(jobs)
    return rows, list(zip(jobs, p, z, x @ r.load(PARENT), strict=True))


class Trace:
    def __init__(self, a, full=False):
        self.a = a
        self.full = full
        self.log = []
        self.release = None
        self.hit = None
        self.n = 0
        self.contact_ticks = 0
        self.opened = None
        self.touch = []
        self.landed = False
        self.impulse = 0.0
        self.rebound = 0
        self.initial_z = None
        self.lift = 0.0
        self.clearance = []

    def attach(self):
        original = Table.contacts

        def sense(t, name, **kwargs):
            contacts, fault = original(t, name, **kwargs)
            if self.initial_z is None:
                self.initial_z = t.d.body(name).xipos[2]
            a = self.a
            if a.history and a.history[-1][0] == "swing" and not self.landed:
                self.sample(t, name, contacts)
            return contacts, fault

        return patch.object(Table, "contacts", sense)

    def sample(self, t, name, touched):
        d = t.d
        body = d.body(name)
        n = self.n
        self.n += 1
        fingers = touched & FINGERS
        cmd = self.a.flow_samples[-1][-1]
        if self.opened is None and cmd >= 0.084 - 1e-7:
            self.opened = n
        if self.release is None:
            if len(fingers) == 2:
                self.lift = max(self.lift, body.xipos[2] - self.initial_z)
            if not touched and self.lift > 0.035:
                self.release = n
        elif fingers:
            if n - self.release < 5:
                self.rebound += 1
                self.release = None
            else:
                if self.hit is None:
                    self.hit = n
                self.contact_ticks += 1
                if not self.touch or self.touch[-1] != sorted(fingers):
                    self.touch.append(sorted(fingers))
                for k, c in enumerate(d.contact):
                    i, j = c.geom
                    if (i in t.parts[name] and t.names[j] in FINGERS) or (
                        j in t.parts[name] and t.names[i] in FINGERS
                    ):
                        import mujoco as mj

                        f = np.zeros(6)
                        mj.mj_contactForce(t.m, d, k, f)
                        self.impulse += float(f[0] * t.m.opt.timestep)
        elif touched:
            self.landed = True
        if self.full == "clearance":
            # Dense reward only. Measure both fingers after the last real gap.
            import mujoco as mj

            if self.release is None:
                self.clearance.clear()
            elif n - self.release in (6, 10, 15, 22, 32, 45, 60):
                dist = min(
                    mj.mj_geomDistance(t.m, d, geom, t.m.geom(finger).id, 0.01, None)
                    for geom in t.parts[name]
                    for finger in FINGERS
                )
                self.clearance.append(dist * 1000)
        elif self.full:
            self.log.append(
                {
                    "ms": n,
                    "contacts": sorted(fingers),
                    "tip": d.site_xpos[t.tip].copy(),
                    "xyz": body.xipos.copy(),
                    "velocity": body.cvel[3:].copy(),
                    "width": float(-np.diff(d.qpos[t.fingers]).item()),
                    "cmd": float(cmd),
                    "ctrl": float(d.ctrl[7] - d.ctrl[8]),
                }
            )
            if self.full == "render":
                self.log[-1].update(
                    q=d.qpos.copy(), axis=d.xaxis[t.m.joint("gripper_joint1").id].copy()
                )

    def metrics(self):
        return {
            **({"clearance": self.clearance} if self.full == "clearance" else {}),
            "open_ms": self.opened,
            "release_ms": self.release,
            "hit_ms": self.hit,
            "contact_ms": self.contact_ticks,
            "bounces": self.rebound,
            "impulse": self.impulse,
            "fingers": self.touch,
        }


def diagnose():
    rows, args = dataset("test")
    b.init()
    records = []
    for row, job in zip(rows, args, strict=True):
        if not (row["recoveries"] and row["recontact"]):
            continue
        a = b.legacy.actor
        trace = Trace(a, True)
        with trace.attach():
            result = b.run(job)
        assert result["recontact"] and trace.hit is not None, (
            row["seed"],
            result["recontact"],
            trace.metrics(),
        )
        records.append(
            dict(
                seed=row["seed"],
                fruit=row["name"],
                distance=row["distance"],
                samples=trace.log,
                **trace.metrics(),
            )
        )
        i = trace.release
        s = trace.log[i]
        k = trace.opened
        print(
            row["seed"],
            row["name"],
            k,
            i,
            trace.hit - i,
            trace.contact_ticks,
            trace.touch[0],
            round(1000 * s["width"], 1),
            round(trace.impulse, 5),
            round(row["distance"], 3),
            flush=True,
        )
    write("r16d_impacts", records)


if __name__ == "__main__":
    diagnose()
