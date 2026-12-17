"""Measure open-scene trajectories against the historical near rim at 1 kHz."""

from unittest.mock import patch

import mujoco as mj
import numpy as np

from . import survey as s
from . import variant as v
from .evaluate import groups


def check(job):
    task, head, tray, gate, clear_center = job
    physics = s.bench.physics
    contacts = physics.Table.contacts
    hits = set()
    rim = ids = offsets = None
    gap = 0.05
    nearest = None

    def observed(t, name, **kwargs):
        nonlocal rim, gap, nearest, ids, offsets
        touch, fault = contacts(t, name, **kwargs)
        if tray:
            if rim is None:
                rim = t.m.geom("tray_north").id
                assert np.allclose(t.d.geom_xmat[rim].reshape(3, 3), np.eye(3))
                ids = np.array(sorted(t.robot))
                ceiling = t.d.geom_xpos[rim, 2] + t.m.geom_size[rim, 2]
                offsets = ceiling + t.m.geom_rbound[ids]
            for g in ids[t.d.geom_xpos[ids, 2] <= offsets + max(0, gap)]:
                dist = mj.mj_geomDistance(t.m, t.d, int(g), rim, max(0.001, gap), None)
                if dist < gap:
                    gap, nearest = float(dist), t.names[g]
        if fault:
            for a, b in t.d.contact.geom:
                if a in t.parts[name] or b in t.parts[name]:
                    continue
                if a in t.robot or b in t.robot:
                    hits.add(
                        "/".join(
                            str(t.names[g] or t.m.body(t.m.geom_bodyid[g]).name)
                            for g in (a, b)
                        )
                    )
        return touch, fault

    with patch.object(physics.Table, "contacts", observed):
        r = v.run((task, gate, head, None), clear_center=clear_center)
    return dict(r, robot_contacts=sorted(hits), rim_gap=gap, nearest=nearest)


if __name__ == "__main__":
    with np.load(s.OUT / "selected.npz") as data:
        head = data["w"]

    def assess(label, tasks, tray):
        packed = s.bench.base.base.b.prepare(tasks)
        with v.pool() as ex:
            rs = list(ex.map(check, ((j, head, tray, v.region, True) for j in packed)))
        v.save(label, rs)
        print(
            label,
            len(rs),
            sum(r["ok"] for r in rs),
            sum(r["hard"] for r in rs),
            sum(bool(r["robot_contacts"]) for r in rs),
            sum(r["rim_gap"] <= 0 for r in rs),
            flush=True,
        )
        for r in rs:
            if r["hard"]:
                print(r["seed"], r["fault"], r["robot_contacts"], r["y"], flush=True)

    assess("corner", [s.grid()[655]], False)
    assess("rim", [j for j in groups() if j[1][1] < -0.165], True)
