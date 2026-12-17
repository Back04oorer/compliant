"""Build a separate r11 directory on Legion using the pinned local r10 files."""

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / "Brian/produce-speed-real-20261216-r10"
PIN = "be371a04be41189e6985373db3751ebf15d43a32db8825d6e9e34e3b5eedaeb4"
MODEL = "b906d6dad5e880be0da388d94c3e1c173a186479eb0c04c4fb2085af2b54807c"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, manifest):
    subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=root, check=True)
    return {Path(line[66:]) for line in (root / manifest).read_text().splitlines()}


def edit(path, old, new):
    src = path.read_text()
    if src.count(old) != 1:
        raise ValueError(f"{path}: expected one occurrence of {old}")
    path.write_text(src.replace(old, new))


def region(path, start, end, new):
    src = path.read_text()
    a = src.index(start)
    b = src.index(end, a + len(start))
    edit(path, src[a:b], new)


def adapt(root):
    # Never retry a motion-time read, including the second preflight after M.
    bridge = root / "scripts/student_right_bridge.py"
    edit(
        bridge,
        """def preflight(interface, *, restore_gripper=False, m_entry=False):
    require_follower(interface)
    state = snapshot(interface)""",
        """def preflight(interface, *, restore_gripper=False, m_entry=False, initial=False):
    from scripts.produce_wrist.startup import initial_feedback
    require_follower(interface)
    state = initial_feedback(snapshot, interface) if initial else snapshot(interface)""",
    )
    edit(
        root / "scripts/student_deploy.py",
        """    preflight(interface, restore_gripper=True, m_entry=topcam == "centered")
    if mit:""",
        """    preflight(interface, restore_gripper=True, m_entry=topcam == "centered", initial=True)
    if mit:""",
    )
    sim = root / "sim/piper_fast_grasp"
    rec = sim / "produce_recovery.py"
    region(
        rec,
        "def supported(xy,",
        "class Policy:",
        """def supported(xy, yaw, center=CENTER):
    from scripts.produce_wrist.bounds import inside
    return inside(xy, yaw, center, HALF)


""",
    )
    speed = sim / "produce_speed_real.py"
    region(
        speed,
        "def supported(lock):",
        "class Selector:",
        """def supported(lock):
    from scripts.produce_wrist.bounds import inside
    xyz, yaw = lock.track.xyza()
    return (np.isfinite(lock.track.pose).all() and np.isfinite(lock.dz)
            and inside(xyz[:2], yaw, CENTER, HALF))


""",
    )
    camera = sim / "produce_camera.py"
    edit(
        camera,
        "outside = np.mean((np.abs(cloud[:, :2]-CENTER) > HALF).any(1)) > .05",
        "from scripts.produce_wrist.bounds import clipped\n            outside = clipped(mask)",
    )
    session = sim / "produce_probe_session.py"
    edit(
        session,
        "class MeasuredProbe(LiveRecovery, Probe):",
        """from scripts.produce_wrist.policy import Wrist
from scripts.produce_wrist.runtime import load_network


class MeasuredProbe(Wrist, LiveRecovery, Probe):""",
    )
    edit(
        session,
        "actor = MeasuredProbe.trained()",
        "actor = MeasuredProbe.trained()\n        actor.select = load_network()",
    )
    edit(
        session,
        "tip_z=self.tip_z,",
        "tip_z=self.tip_z,\n                    wrist_action=self.choice.tolist(),",
    )
    region(
        session,
        "            angle = abs((np.degrees(yaw)",
        "        if not np.isfinite(view.models",
        """            return uid + " 超出 55 cm 水平半径，请移向框内"
""",
    )
    edit(session, " 轮廓贴边", " 轮廓被画面裁切")
    live = sim / "produce_probe_live.py"
    edit(
        live,
        "from .produce_recovery_live import zone",
        """from scripts.produce_wrist.bounds import area
from .produce_recovery import CENTER, HALF""",
    )
    edit(live, "view.zone = zone(K, base)", "view.zone = area(K, base, CENTER, HALF)")
    edit(
        live,
        "30×30 cm 抓取中心，边缘可能拒绝",
        "PPO 自选腕姿，目标中心须在青框内且水平半径不超过 55 cm",
    )
    edit(
        live,
        "if not (\n            carry > first",
        'if not (\n            all(len(row["wrist_action"]) == 9 and np.isfinite(row["wrist_action"]).all() for row in rows)\n            and carry > first',
    )
    check = sim / "produce_probe_check.py"
    edit(
        check,
        "    verify_trials(traces)",
        """    from .produce_recovery import supported
    if supported(np.array([-.56, -.165]), -np.pi/2):
        raise RuntimeError("r11 远端角落未排除")
    traces.extend(run({"banana": (-.40, .06, 1.50)}))
    traces.extend(run({"carrot": (-.35, -.14, -.84)}))
    verify_trials(traces)""",
    )
    for path in [
        check,
        live,
        session,
        sim / "produce_probe_window.py",
        root / "scripts/student_deploy.py",
    ]:
        text = path.read_text()
        if "r10" not in text:
            raise ValueError(path)
        path.write_text(text.replace("r10", "r11").replace("R10", "R11"))
    bridge = root / "scripts/student_policy_bridge.py"
    edit(
        bridge,
        'variant="produce_probe_r10"',
        f'variant="produce_wrist_r11", wrist="produce_wrist/margin", wrist_sha256="{MODEL}", reach_radius_m=0.55',
    )


def build():
    if (
        digest(BASE / "speed.sha256") != PIN
        or digest(ROOT / "outputs/produce_wrist/margin.npz") != MODEL
    ):
        raise ValueError("r10 or r11 digest mismatch")
    old = verify(BASE, "speed.sha256")
    new = verify(ROOT, "r11-inputs.sha256") | {Path("r11-inputs.sha256")}
    for p in old - new:
        dest = ROOT / p
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / p, dest)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (ROOT / mesh).symlink_to(
        (BASE / mesh).resolve(strict=True), target_is_directory=True
    )
    adapt(ROOT)
    # The copied r10 input manifest refers to pre-adaptation source files.
    # Preserve it as provenance, the new complete manifest checks the installed code.
    paths = old | new
    manifest = ROOT / "speed.sha256"
    manifest.write_text("".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(paths)))
    verify(ROOT, "speed.sha256")
    print("r11", len(paths), digest(manifest))


if __name__ == "__main__":
    build()
