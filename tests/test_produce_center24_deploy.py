"""r24 deployment contract checks. No transports or hardware."""

from pathlib import Path

import numpy as np
import pytest

from scripts.produce_center24 import install_menu, package, runtime
from scripts.produce_coast22 import policy as coast
from scripts.produce_dive23 import policy as dive

OUT = Path("outputs/produce_center24")
pytestmark = pytest.mark.skipif(
    not (OUT / "r24.npz").is_file(), reason="local candidate required"
)


def test_center_and_dive_heads():
    for model, pin, shape, parent in [
        ("produce_center24/r24", runtime.R24, coast.SHAPE, runtime.reach.PIN),
        ("produce_dive23/r23", runtime.R23, dive.SHAPE, runtime.R22),
    ]:
        w = runtime.weights(model, pin, shape, parent)
        assert np.isfinite(w).all() and w.shape == shape
        with pytest.raises(ValueError):
            runtime.weights(model, pin, shape, "invalid")
        with pytest.raises(ValueError):
            runtime.weights(model, "invalid", shape, parent)
    np.testing.assert_array_equal(
        runtime.weights(
            "produce_center24/r24", runtime.R24, coast.SHAPE, runtime.reach.PIN
        ),
        np.load(OUT / "joint36.npz")["w"],
    )


def test_coast_restarts_each_target():
    class Actor:
        def begin(self, selection, seed):
            self.selected = selection

    class Session(runtime.Center, Actor):
        weights24 = np.zeros(coast.SHAPE)

    actor = Session()
    actor.begin("first", None)
    head = actor.coast24
    head.i = 122
    head.filtered = np.ones(7)
    actor.begin("next", None)
    assert actor.coast24 is not head and actor.coast24.delayed
    assert actor.coast24.i == 0 and actor.coast24.filtered is None
    assert actor.selected == "next"


def test_build_matches_menu(tmp_path):
    if not package.BASE.exists():
        pytest.skip("local r21 tree required")
    package.build(tmp_path)
    assert package.digest(tmp_path / "speed.sha256") == install_menu.NEW_PIN
    old = package.verify(package.BASE, "speed.sha256")
    changed = {
        str(p)
        for p in old
        if package.digest(package.BASE / p) != package.digest(tmp_path / p)
    }
    assert changed == {
        "scripts/produce_hz200/runtime.py",
        "scripts/student_policy_bridge.py",
        "scripts/student_deploy.py",
        *(
            f"sim/piper_fast_grasp/produce_probe_{s}.py"
            for s in ["window", "live", "session", "check"]
        ),
    }
    motor = (tmp_path / "scripts/produce_hz200/runtime.py").read_text()
    assert (
        motor.index("super().next_target(state)")
        < motor.index("self.coast24.apply")
        < motor.index("x = observed(")
    )
    assert motor.index("self.coast24.apply") < motor.index("check_position(out[:7]")
