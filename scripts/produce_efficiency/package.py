"""Build only in a fresh sibling of the verified r17d depth package."""

from pathlib import Path
from shutil import copy2

from scripts.produce_wrist.package_r11 import digest, edit, verify

PIN = "f4d8e9a3596cd2166d8d5a9108a464eb1dd61687169636bb20713d45d6be0407"
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent / "produce-speed-real-20261217-r17d-depth"


def adapt():
    sim = ROOT / "sim/piper_fast_grasp"
    session = sim / "produce_probe_session.py"
    live = sim / "produce_probe_live.py"
    loop = sim / "produce_recovery_loop.py"
    edit(
        session,
        "from scripts.produce_separation.runtime import Release, attach",
        """from scripts.produce_separation.runtime import Release
from scripts.produce_efficiency.runtime import Efficient, attach
from scripts.produce_efficiency.planar import usable""",
    )
    edit(
        session,
        "class MeasuredProbe(Release, BaseProbe):",
        "class MeasuredProbe(Efficient, Release, BaseProbe):",
    )
    edit(
        session,
        "r17_open_tick=self.age17,",
        "r17_open_tick=self.age17,\n                    r18_enabled=self.z18 is not None,",
    )
    edit(session, '"FP 3D" not in label', "not usable(view,n,label)")
    edit(session, "等待有效 FP 3D", "等待有效 FP 3D 或香蕉桌面定位")
    edit(
        loop,
        "class FreshView:",
        "from scripts.produce_efficiency.planar import usable\n\nclass FreshView:",
    )
    edit(
        loop,
        '"FP 3D" not in text for text in view.labels.values()',
        "not usable(view,n,text) for n,text in view.labels.items()",
    )
    edit(
        live,
        "from scripts.produce_separation.runtime import verify_feedback",
        "from scripts.produce_efficiency.runtime import verify_feedback",
    )
    edit(live, "        CameraView,\n", "")
    edit(
        live,
        "    with quiet_preload():",
        "    from scripts.produce_efficiency.planar import TableView as CameraView\n    with quiet_preload():",
    )
    edit(
        live,
        "稳定识别后自动抓抛。",
        "稳定识别后自动抓抛。香蕉可用 FP 2D TABLE，抛后缓收。",
    )
    sha = digest(ROOT / "outputs/produce_efficiency/selected.npz")
    edit(
        ROOT / "scripts/student_policy_bridge.py",
        'variant="produce_separation_r17d"',
        f'variant="produce_efficiency_r18", efficiency_sha256="{sha}", banana_table=True',
    )
    for file in (
        session,
        live,
        sim / "produce_probe_window.py",
        sim / "produce_probe_check.py",
        ROOT / "scripts/student_deploy.py",
    ):
        file.write_text(file.read_text().replace("r17d", "r18").replace("R17D", "R18"))


def build():
    if digest(BASE / "speed.sha256") != PIN:
        raise ValueError("unexpected r17d package")
    old = verify(BASE, "speed.sha256")
    new = verify(ROOT, "efficiency.sha256") | {Path("efficiency.sha256")}
    if old & new:
        raise ValueError("package overlap")
    for p in old:
        dest = ROOT / p
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True, parents=True)
        copy2(BASE / p, dest)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (ROOT / mesh).symlink_to(
        (BASE / mesh).resolve(strict=True), target_is_directory=True
    )
    adapt()
    manifest = ROOT / "speed.sha256"
    manifest.write_text(
        "".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(old | new))
    )
    verify(ROOT, "speed.sha256")
    print(digest(manifest))


if __name__ == "__main__":
    build()
