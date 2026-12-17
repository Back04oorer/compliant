"""Build a new Legion sibling from an unmodified, hash-pinned r18 package."""

from pathlib import Path
from shutil import copy2

from scripts.produce_wrist.package_r11 import digest, edit, region, verify

PIN = "476ce4797f8015c18c4dcd4f3323e42d6830aab3ee094bdefd62e222956e15dc"
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent / "produce-speed-real-20261217-r18-8ldFs5"


def update_vision(root):
    sim = root / "sim/piper_fast_grasp"
    window = sim / "produce_probe_window.py"
    edit(
        window,
        "from scripts.produce_wrist.supply import handle",
        "from scripts.produce_wrist.supply import handle\nfrom scripts.produce_directness.vision import Tracking",
    )
    edit(
        window,
        "    with ThreadPoolExecutor(max_workers=1) as worker:",
        """    with ThreadPoolExecutor(max_workers=1) as infer, ThreadPoolExecutor(max_workers=1) as worker:
        tracker=Tracking(view, infer)""",
    )
    region(
        window,
        "                lock = None\n                if task is not None:",
        "                labels = lines",
        """                display, marks, lock = tracker.poll(loop, task, rgb, depth, stamp, read)
                image = view.draw(display, marks, "")
""",
    )
    real = sim / "produce_speed_real.py"
    edit(
        real,
        "class Measured(SpeedEnvelope, OneShot):",
        "from scripts.produce_directness.vision import verify_reply\n\nclass Measured(SpeedEnvelope, OneShot):",
    )
    region(
        real,
        "                if (\n                    not isinstance(reply, dict)",
        "                count += 1",
        "                verify_reply(reply, count + 1, target, phase)\n",
    )
    edit(
        real,
        'raise RuntimeError("相机帧过期")',
        'raise RuntimeError(f"第 {count + 1} 步 {phase} 相机采集帧过期，指令未发送")',
    )


def update_policy(root):
    sim = root / "sim/piper_fast_grasp"
    session = sim / "produce_probe_session.py"
    live = sim / "produce_probe_live.py"
    edit(
        session,
        "from scripts.produce_efficiency.runtime import Efficient, attach",
        "from scripts.produce_efficiency.runtime import Efficient\nfrom scripts.produce_directness.runtime import Directness, attach",
    )
    edit(
        session,
        "class MeasuredProbe(Efficient, Release, BaseProbe):",
        "class MeasuredProbe(Directness, Efficient, Release, BaseProbe):",
    )
    edit(
        session,
        "r18_enabled=self.z18 is not None,",
        "r18_enabled=self.z18 is not None,\n                    r19_action=self.delta19.tolist(),",
    )
    edit(
        live,
        "from scripts.produce_efficiency.runtime import verify_feedback",
        "from scripts.produce_directness.runtime import verify_feedback",
    )
    model = digest(root / "outputs/produce_directness/selected.npz")
    edit(
        root / "scripts/student_policy_bridge.py",
        'variant="produce_efficiency_r18"',
        f'variant="produce_directness_r19", directness_sha256="{model}", inference="async"',
    )
    for p in [
        session,
        live,
        sim / "produce_probe_check.py",
        sim / "produce_probe_window.py",
        root / "scripts/student_deploy.py",
    ]:
        p.write_text(
            p.read_text()
            .replace("r18 ", "r19 ")
            .replace("OFFLINE r18", "OFFLINE r19")
            .replace("r18，", "r19，")
            .replace("R18 ", "R19 ")
        )


def build():
    if digest(BASE / "speed.sha256") != PIN:
        raise ValueError("unexpected r18 package")
    old = verify(BASE, "speed.sha256")
    new = verify(ROOT, "directness.sha256") | {Path("directness.sha256")}
    if old & new:
        raise ValueError("package overlap")
    for p in old:
        target = ROOT / p
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(exist_ok=True, parents=True)
        copy2(BASE / p, target)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (ROOT / mesh).symlink_to(
        (BASE / mesh).resolve(strict=True), target_is_directory=True
    )
    update_vision(ROOT)
    update_policy(ROOT)
    manifest = ROOT / "speed.sha256"
    manifest.write_text(
        "".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(old | new))
    )
    verify(ROOT, "speed.sha256")
    print(digest(manifest))


if __name__ == "__main__":
    build()
