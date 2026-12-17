"""Holdout assessment of a frozen r21 on new seeds, stratified by region."""

import sys
from hashlib import sha256

import numpy as np

from scripts.produce_wrist.bounds import inside

from . import survey as s
from . import train
from . import variant as v
from .edges import sample


def old_gate(xy, yaw, center=s.CENTER):
    return inside(xy, yaw, center, s.HALF)


def groups():
    # Two equal outer strips and twice as many old-area samples. Report separately.
    raw = train.strips(1620, 74461, 261000000)
    a = raw + [t for t in train.strips(1620, 88123, 262200000) if s.prior(t[1][:2])]
    return a


def limits(rs):
    return [r["seed"] for r in rs if r["hard"]]


def assess(mat, suites):
    cases = groups()
    packed = s.bench.base.base.b.prepare(cases)
    core = [j for j in packed if s.prior(j[0][1][:2])]
    new = [j for j in packed if not s.prior(j[0][1][:2])]
    for label, tasks in [
        ("plus", [j for j in new if j[0][1][1] > 0.135]),
        ("minus", [j for j in new if j[0][1][1] < -0.165]),
        ("original", core),
    ]:
        if label not in suites:
            continue
        with v.pool() as ex:
            rs = v.batch(ex, tasks, mat)
        v.save(label, rs)
        print(label, train.metrics(rs), limits(rs), flush=True)
    if "original_r20" in suites:
        with v.pool() as ex:
            old = list(ex.map(s.trial, ((t, old_gate) for t in core), chunksize=2))
        v.save("original_r20", old)
        print("original_r20", train.metrics(old), limits(old), flush=True)
    # Oversample wrist orientations with little J6 margin independently.
    probe = [
        t
        for t in train.strips(1080, 2556, 263100000, True)
        if t[0] % 3 == 2 and t[1][1] > 0.135
    ]
    if "stress" in suites:
        with v.pool() as ex:
            rs = v.batch(ex, s.bench.base.base.b.prepare(probe), mat)
        v.save("stress", rs)
        print("stress", train.metrics(rs), limits(rs), flush=True)
    grid = [j for j in s.grid() if v.region(j[1][:2], j[1][2])]
    for label, jobs, head in [
        ("grid21", s.bench.base.base.b.prepare(grid), mat),
        ("extra_zero", new, None),
    ]:
        if label in suites:
            with v.pool() as ex:
                rs = v.batch(ex, jobs, head)
            v.save(label, rs)
            print(label, train.metrics(rs), limits(rs), flush=True)


def regression(ex, mat):
    grid = s.grid()
    bands = sample(600, 88529, 252000000)
    cases = [
        j
        for raw, tag in [(grid, "grid"), (bands, "edges")]
        for j, r in zip(raw, s.read(tag), strict=True)
        if v.region(j[1][:2], j[1][2]) and (r["hard"] or r["bridge_rejects"])
    ]
    rs = v.batch(ex, s.bench.base.base.b.prepare(cases), mat)
    v.save("regression", rs)
    print("regression", train.metrics(rs), limits(rs), flush=True)


if __name__ == "__main__":
    names = {
        "regression",
        "plus",
        "minus",
        "original",
        "original_r20",
        "stress",
        "grid21",
        "extra_zero",
    }
    suites = set(sys.argv[2:]) or names
    if sys.argv[1:2] != ["--frozen"] or not suites <= names:
        raise ValueError("use --frozen to evaluate the selected head")
    with np.load(s.OUT / "head.npz") as cp:
        mat, epoch = cp["w"], int(cp["epoch"])
    assert mat.shape == v.SHAPE and epoch > 0
    np.savez(
        s.OUT / "selected.npz",
        w=mat,
        epoch=epoch,
        reference_hz=100,
        hz=200,
        parent=sha256((s.bench.OUT / "selected.npz").read_bytes()).hexdigest(),
        bounds=[-0.56, -0.26, -0.215, 0.185, 0.55],
    )
    if "regression" in suites:
        with v.pool() as ex:
            regression(ex, mat)
    assess(mat, suites)
