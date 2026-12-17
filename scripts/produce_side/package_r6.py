"""Build the pinned r6 package in a fresh staging directory on Legion."""

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / "Brian/produce-speed-real-20261216-r5"
PIN = "7c106b72b14c3ec30f7d0e3ede9ae643b9125557063bef019d2c26dbd2855f2b"
SIDE = "7525f180b8ed5c64af80be684b5197d79cb9b83d4bbaacf5be521822da9245da"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root, manifest):
    subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=root, check=True)
    return {Path(row[66:]) for row in (root / manifest).read_text().splitlines()}


def edit(path, changes):
    text = path.read_text()
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"{path}: unexpected r5 content at {before}")
        text = text.replace(before, after)
    path.write_text(text)


def assemble():
    if (
        digest(BASE / "speed.sha256") != PIN
        or digest(ROOT / "outputs/produce_side/selected.npz") != SIDE
    ):
        raise RuntimeError("R5 manifest or horizontal policy mismatch")
    old = verify(BASE, "speed.sha256")
    new = verify(ROOT, "inputs.sha256")
    for path in old - new:
        dest = ROOT / path
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / path, dest)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (ROOT / mesh).symlink_to(
        (BASE / mesh).resolve(strict=True), target_is_directory=True
    )
    scripts = ROOT / "scripts"
    edit(scripts / "student_right", [("produce_speed_check", "produce_side_check")])
    edit(
        scripts / "student_deploy.py",
        [("打开速度约束 PPO 真机窗口", "打开 r6 横抛 PPO 真机窗口（−Y）")],
    )
    edit(
        ROOT / "sim/piper_fast_grasp/produce_speed_live.py",
        [
            (
                "from .produce_uplift import Uplift",
                "from .produce_side_real import LiveSide",
            ),
            ("actor = Uplift()", "actor = LiveSide.trained()"),
            ("Speed PPO | G moves arm", "r6 SIDE PPO -Y | G moves arm"),
            ('"REAL | "', '"REAL r6 -Y | "'),
            (
                "真机。每次清场确认后按 G 一次",
                "真机横抛 r6。−Y 方向可越过原接料盘，每次清场确认后按 G 一次",
            ),
        ],
    )
    old_swing = digest(ROOT / "outputs/toss_audit/selected.npz")
    edit(
        scripts / "student_policy_bridge.py",
        [
            (
                "from student_joint_limits import check_limits",
                "from student_joint_limits import check_limits\nfrom sim.piper_fast_grasp.produce_side_limits import check_position, check_speed",
            ),
            (
                '        if max(map(abs, state.qd)) >= 5.0:\n            raise ValueError("实测关节速度达到 5 rad/s，停止下发")\n        target = list(request["target"])',
                '        check_speed(state.qd, "桥接实测")\n        check_position(state.q, "桥接实测")\n        target = list(request["target"])\n        check_position(target[:7], "桥接指令")',
            ),
            ('variant="produce_uplift_r5"', 'variant="produce_side_r6"'),
            (
                'policy="toss_audit/selected"',
                'policy="produce_side/selected", throw_axis="-Y"',
            ),
            (
                f'swing_sha256="{old_swing}"',
                f'grasp_residual_sha256="{old_swing}", swing_sha256="{SIDE}"',
            ),
        ],
    )
    paths = old | new | {Path("inputs.sha256")}
    manifest = ROOT / "speed.sha256"
    manifest.write_text("".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(paths)))
    verify(ROOT, manifest.name)
    print("r6", len(paths), "files", digest(manifest))


if __name__ == "__main__":
    assemble()
