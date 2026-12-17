"""Build an isolated Legion r10 release from a checksum-verified r9 runtime."""

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / "Brian/produce-speed-real-20261216-r9"
PIN = "6c0c766e8a0a67d80f539e1e7d096e3d14967a6fc506255d0dc08b7463129022"
PROBE = "a5a15e509eb2494c4fa4f1757d8e1548546cf62729752fa448d18c22073858e5"
ARC = "5a143b9d92fc94924f9770f83e53fa4c522582d4acc2a2811800d05328d79845"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, manifest):
    subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=root, check=True)
    return {Path(line[66:]) for line in (root / manifest).read_text().splitlines()}


def edit(path, changes):
    data = path.read_text()
    for old, new in changes:
        if data.count(old) != 1:
            raise ValueError(f"{path} unexpected r9 text {old}")
        data = data.replace(old, new)
    path.write_text(data)


def assemble():
    if (
        digest(BASE / "speed.sha256") != PIN
        or digest(BASE / "outputs/produce_arc65/selected.npz") != ARC
        or digest(ROOT / "outputs/produce_probe/policy.npz") != PROBE
    ):
        raise ValueError("runtime or checkpoint mismatch")
    old = verify(BASE, "speed.sha256")
    new = verify(ROOT, "inputs.sha256") | {Path("inputs.sha256")}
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
    sim = ROOT / "sim/piper_fast_grasp"
    # Use the six r9 physical scenarios with the exact r10 session factory.
    check = sim / "produce_probe_check.py"
    shutil.copy2(sim / "produce_recovery_check.py", check)
    edit(
        check,
        [
            ("R9 device-free", "R10 device-free"),
            (
                "from .produce_recovery_real import LiveSession",
                "from .produce_probe_live import new_session, verify_trials",
            ),
            ("loop = LiveSession()", "loop = new_session()"),
            ("OFFLINE r9", "OFFLINE r10"),
            (
                "    return traces\n\n\nif __name__",
                "    verify_trials(traces)\n    return traces\n\n\nif __name__",
            ),
        ],
    )
    edit(
        scripts / "student_right",
        [
            ("produce_recovery_check", "produce_probe_check"),
            ("produce_recovery_live", "produce_probe_live"),
        ],
    )
    edit(
        scripts / "student_deploy.py",
        [
            (
                "r9 连续低弧线（−Y），PPO 自主重抓，G 启动循环",
                "r10 连续低弧线（−Y），闭爪试提，PPO 自主重抓，清场且 READY 后按 G 启动循环",
            ),
        ],
    )
    edit(
        scripts / "student_policy_bridge.py",
        [
            (
                'variant="produce_recovery_r9", recovery="produce_recovery/policy"',
                f'variant="produce_probe_r10", recovery="produce_probe/policy", recovery_sha256="{PROBE}"',
            ),
        ],
    )
    paths = old | new | {check.relative_to(ROOT)}
    manifest = ROOT / "speed.sha256"
    manifest.write_text("".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(paths)))
    verify(ROOT, manifest.name)
    print("r10", len(paths), "files", digest(manifest))


if __name__ == "__main__":
    assemble()
