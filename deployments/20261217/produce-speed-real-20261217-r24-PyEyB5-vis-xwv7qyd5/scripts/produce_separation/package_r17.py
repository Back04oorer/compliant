"""Build a new, independent r17d directory using Legion's verified r12 base."""

import shutil
from pathlib import Path

from scripts.produce_wrist.package_r11 import digest, edit, verify

BASE = Path.home() / "Brian/produce-speed-real-20261216-r12"
PIN = "3f7c88fe282d422785722ef8888d2cc8a74a69d64a92f8a657e444430006ce6b"
ROOT = Path(__file__).resolve().parents[2]


def adapt(root):
    sim = root / "sim/piper_fast_grasp"
    session = sim / "produce_probe_session.py"
    edit(
        session,
        "from scripts.produce_smooth.runtime import Smooth, attach",
        "from scripts.produce_smooth.policy import Smooth\n"
        "from scripts.produce_separation.runtime import Release, attach",
    )
    edit(session, "class MeasuredProbe(Smooth,", "class BaseProbe(Smooth,")
    edit(
        session,
        "from scripts.produce_wrist.supply import Supply",
        "class MeasuredProbe(Release, BaseProbe):\n    pass\n\n\n"
        "from scripts.produce_wrist.supply import Supply",
    )
    edit(
        session,
        "r12_raw_peak=float(self.raw_peak),",
        """r12_raw_peak=float(self.raw_peak),
                    r17_open_tick=self.age17,
                    r17_decisions=self.decisions_this_tick(),
                    r17_release_active=bool(0 < self.age17 <= 21 and self.z17 is not None),""",
    )
    live = sim / "produce_probe_live.py"
    edit(
        live,
        "from scripts.produce_smooth.runtime import verify_feedback",
        "from scripts.produce_separation.runtime import verify_feedback",
    )
    edit(
        live,
        'if row["decision_stage"] == CARRY)',
        'if any(s == CARRY for s, _ in row["r17_decisions"]))',
    )
    # verify_lifts checks the complete OPEN -> CLEAR sequence at the actual
    # decision and the most recent CARRY on all reopen and observe ticks.
    edit(
        live,
        """            and all(
                row["decision_stage"] == CARRY
                for row in rows
                if row["phase"] == "reopen"
            )
""",
        "",
    )
    model = digest(root / "outputs/produce_separation/r17d.npz")
    edit(
        root / "scripts/student_policy_bridge.py",
        'variant="produce_smooth_r12"',
        f'variant="produce_separation_r17d", release_model="produce_separation/r17d", release_sha256="{model}"',
    )
    for p in (
        session,
        live,
        sim / "produce_probe_window.py",
        sim / "produce_probe_check.py",
        root / "scripts/student_deploy.py",
    ):
        # Preserve the original names of the r12 estimator channels.
        old = p.read_text()
        new = (
            old.replace("r12 ", "r17d ")
            .replace("OFFLINE r12", "OFFLINE r17d")
            .replace("r12，", "r17d，")
            .replace("R12 ", "R17D ")
        )
        if old == new or "r12 " in new:
            raise ValueError(p)
        p.write_text(new)


def build():
    if digest(BASE / "speed.sha256") != PIN:
        raise ValueError("r12 digest mismatch")
    files = verify(BASE, "speed.sha256")
    new = verify(ROOT, "separation.sha256") | {Path("separation.sha256")}
    if files & new:
        raise ValueError("unexpected overlap with r12")
    for p in files:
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
    print("r17d", digest(manifest))


if __name__ == "__main__":
    build()
