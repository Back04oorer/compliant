"""Make an independent r12 package in a new staging directory on Legion."""

import shutil
from pathlib import Path

from scripts.produce_wrist.package_r11 import digest, edit, verify

BASE = Path.home() / "Brian/produce-speed-real-20261216-r11b"
PIN = "c217b4161cdfa74e6c5fd0e7d6d340b1d4672a78aa5770c90c67fc7caeb06756"
ROOT = Path(__file__).resolve().parents[2]


def adapt(root):
    sim = root / "sim/piper_fast_grasp"
    session = sim / "produce_probe_session.py"
    edit(
        session,
        "from scripts.produce_wrist.runtime import load_network",
        "from scripts.produce_smooth.runtime import Smooth, attach",
    )
    edit(
        session,
        "class MeasuredProbe(Wrist, LiveRecovery, Probe):",
        "class MeasuredProbe(Smooth, Wrist, LiveRecovery, Probe):",
    )
    edit(session, "actor.select = load_network()", "attach(actor)")
    edit(
        session,
        "wrist_action=self.choice.tolist(),",
        """wrist_action=self.choice.tolist(),
                    r12_guard_peak=float(self.guard_peak),
                    r12_raw_peak=float(self.raw_peak),""",
    )
    live = sim / "produce_probe_live.py"
    edit(
        live,
        "    for rows in traces:",
        """    from scripts.produce_smooth.runtime import verify_feedback
    for rows in traces:
        verify_feedback(rows)""",
    )
    bridge = root / "scripts/student_policy_bridge.py"
    model = digest(root / "outputs/produce_smooth/r12.npz")
    edit(
        bridge,
        'variant="produce_wrist_r11b"',
        f'variant="produce_smooth_r12", feedback_model="produce_smooth/r12", feedback_sha256="{model}"',
    )
    for path in [
        session,
        live,
        sim / "produce_probe_window.py",
        sim / "produce_probe_check.py",
        root / "scripts/student_deploy.py",
    ]:
        old = path.read_text()
        src = old.replace("r11b", "r12").replace("R11B", "R12")
        if src == old:
            raise ValueError(path)
        path.write_text(src)


def build():
    if digest(BASE / "speed.sha256") != PIN:
        raise ValueError("r11b digest mismatch")
    files = verify(BASE, "speed.sha256")
    new = verify(ROOT, "smooth.sha256") | {Path("smooth.sha256")}
    for p in files - new:
        target = ROOT / p
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / p, target)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (ROOT / mesh).symlink_to(
        (BASE / mesh).resolve(strict=True), target_is_directory=True
    )
    adapt(ROOT)
    manifest = ROOT / "speed.sha256"
    manifest.write_text(
        "".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(files | new))
    )
    verify(ROOT, "speed.sha256")
    print("r12", digest(manifest))


if __name__ == "__main__":
    build()
