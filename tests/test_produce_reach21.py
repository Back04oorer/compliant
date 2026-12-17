"""Offline checks for the r21 workspace survey."""

from collections import Counter

import numpy as np
import pytest

from scripts.produce_reach21 import report, static
from scripts.produce_reach21 import survey as s
from scripts.produce_reach21 import variant as v
from scripts.produce_reach21.evaluate import groups
from scripts.produce_reach21.middle import middle, perimeter, sample


def test_separate_extension_holdout():
    assert all(middle(t[1][:2], t[1][2]) for t in s.grid() if s.prior(t[1][:2]))
    assert not middle((-0.51, 0.185), 0) and not middle((-0.334, 0.155), 0)
    assert not middle((-0.40, -0.20), 0)
    test = sample()
    assert len(test) == 1200
    assert all(middle(t[1][:2], t[1][2]) and not s.prior(t[1][:2]) for t in test)
    assert not {t[0] for t in test}.intersection(t[0] for t in groups())
    assert len(perimeter()) == 378 and all(
        middle(t[1][:2], t[1][2]) for t in perimeter()
    )


def test_geometry_and_sampling():
    assert len(s.grid()) == 143 * 18
    assert sum(s.prior(t[1][:2]) for t in s.grid()) == 756
    assert sum(v.region(t[1][:2], t[1][2]) for t in s.grid()) == 954
    assert v.region((-0.41, -0.215), 0) and v.region((-0.41, 0.185), 0)
    assert not v.region((-0.55, -0.165), 0)
    assert not v.region((-0.41, 0.1851), 0)
    assert not v.region((-0.41, 0.185), np.nan)
    assert not v.region((np.nan, 0.10), 0)
    assert report.area(-21.5, 18.5) / report.area(-16.5, 13.5) == pytest.approx(
        1.30749, abs=1e-4
    )
    test = groups()
    assert len({j[0] for j in test}) == len(test) == 2160
    assert all(v.region(j[1][:2], j[1][2]) for j in test)
    counts = Counter((j[0] % 3, s.prior(j[1][:2])) for j in test)
    assert len(counts) == 6 and set(counts.values()) == {360}


def test_static_pair():
    static.setup()
    low, high, margin = static.point((-0.41, -0.015, 0))
    assert low and high and margin > 0
    np.testing.assert_allclose(
        static.d.site_xpos[static.t.tip], [-0.41, -0.015, 0.09], atol=0.002
    )
    assert static.clear()


def test_completion_keeps_censored_trials():
    rows = [
        {
            "ok": ok,
            "px": px,
            "hard": False,
            "near": True,
            "lift": 0.07,
            "bridge_rejects": 0,
            "retries": 1,
        }
        for ok, px in [(True, 1.9), (True, 2.0), (False, 50.0)]
    ]
    result = report.stats(rows)
    assert result["n"] == 3 and result["full"] == result["success"] == 2
    assert result["success_full"] == 1
    assert result["retry_ok"] == 2


@pytest.mark.skipif(
    not (s.OUT / "selected.npz").exists(),
    reason="requires local r21 and parent weights",
)
def test_lemon_at_positive_edge():
    with np.load(s.OUT / "selected.npz") as cp:
        w = cp["w"]
    pick = v.flow.Flow.pick_throw
    inside = v.retry.inside
    s.init()
    try:
        job = s.bench.base.base.b.prepare([s.grid()[1118]])[0]
        before = s.trial((job, s.scan))
        r = v.run((job, v.region, w, None))
        assert before["fault"] == "position" and before["reserve"][5] < 0
        assert r["ok"] and r["reserve"][5] > 0.03
        narrow = v.run((job, middle, w, None), clear_center=False)
        assert narrow["ok"] and narrow["reserve"][5] > 0.03
        assert v.flow.Flow.pick_throw is pick and v.retry.inside is inside
    finally:
        s.bench.base.init()
