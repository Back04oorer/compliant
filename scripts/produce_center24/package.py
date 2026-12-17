"""Create a separate deployable tree from the verified r21 package and r24 files."""

import sys
from pathlib import Path
from shutil import copy2

from scripts.produce_reach21.package import ROOT, digest, edit, verify

PRIOR = "dd8b6420987602a8448149880dda1725890d831b3988786fe15ad18b21ab627f"
BASE = ROOT / "outputs/produce_reach21/r21-package-VIy4Ys"
INPUTS = "config/candidates/legion-center-r24-inputs-20261217.sha256"
MESH = Path("sim/assets/agx_arm_description/agx_arm_urdf")


def adapt(root):
    sim = root / "sim/piper_fast_grasp"
    session = sim / "produce_probe_session.py"
    edit(
        session,
        "from scripts.produce_reach21.runtime import attach",
        "from scripts.produce_center24.runtime import Center, attach",
    )
    edit(
        session,
        "class MeasuredProbe(LiveMotor,",
        "class MeasuredProbe(Center, LiveMotor,",
    )
    # Exactly where produce_coast22.bench wraps DualRate.next_target during training.
    # The existing r20 residual, jaw shaping and all final checks follow this call.
    edit(
        root / "scripts/produce_hz200/runtime.py",
        "        cmd = super().next_target(state)",
        "        cmd = super().next_target(state)\n        self.coast24.apply(self, state, cmd, mid)",
    )
    check = sim / "produce_probe_check.py"
    edit(
        check,
        "        rows = sim.targets[start:]",
        """        rows = sim.targets[start:]
        if actor.coast24.i != (0 if mode == "empty" else 122):
            raise RuntimeError("r24 随挥时序不匹配")""",
    )
    for p in (
        session,
        check,
        sim / "produce_probe_live.py",
        sim / "produce_probe_window.py",
        root / "scripts/student_deploy.py",
    ):
        p.write_text(
            p.read_text()
            .replace("r21 200 Hz", "r24 200 Hz")
            .replace("抛后缓收", "PPO 抛后高位回收")
        )
    bridge = root / "scripts/student_policy_bridge.py"
    w24 = digest(root / "outputs/produce_center24/r24.npz")
    w23 = digest(root / "outputs/produce_dive23/r23.npz")
    edit(
        bridge,
        'variant="produce_reach_r21"',
        f'variant="produce_center_r24", r24_sha256="{w24}", r23_sha256="{w23}"',
    )


def build(root):
    if digest(BASE / "speed.sha256") != PRIOR:
        raise ValueError("unexpected r21 package")
    old = verify(BASE, "speed.sha256")
    new = verify(ROOT, INPUTS)
    if old & new or any(root.iterdir()):
        raise ValueError("require an empty destination and disjoint inputs")
    for p in sorted(old | new):
        dest = root / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy2((BASE if p in old else ROOT) / p, dest)
    (root / MESH).symlink_to(
        (BASE / MESH).resolve(strict=True), target_is_directory=True
    )
    adapt(root)
    manifest = root / "speed.sha256"
    manifest.write_text(
        "".join(f"{digest(root / p)}  {p}\n" for p in sorted(old | new))
    )
    verify(root, "speed.sha256")
    print(digest(manifest))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
