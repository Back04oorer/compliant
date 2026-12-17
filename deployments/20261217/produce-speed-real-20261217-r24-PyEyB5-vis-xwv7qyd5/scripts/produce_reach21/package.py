"""Build an isolated r21 tree using verified files of a local r20 package."""

from hashlib import sha256
from pathlib import Path
from shutil import copy2
from subprocess import run

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent / "produce-speed-real-20261217-r20-oqiYpl"
PRIOR = "2e0d98cbec34a8f440447c8131d057f87f5ef2e6b8dcdc0f31dbac2f54ac72bb"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(root, name):
    run(["sha256sum", "--quiet", "-c", name], cwd=root, check=True)
    return {Path(line[66:]) for line in (root / name).read_text().splitlines()}


def edit(path, old, new):
    s = path.read_text()
    if s.count(old) != 1:
        raise ValueError((path, old))
    path.write_text(s.replace(old, new))


def adapt(root):
    sim = root / "sim/piper_fast_grasp"
    session = sim / "produce_probe_session.py"
    edit(
        session,
        "from scripts.produce_hz200.runtime import LiveMotor, attach",
        "from scripts.produce_hz200.runtime import LiveMotor\nfrom scripts.produce_reach21.runtime import attach",
    )
    edit(
        session,
        "if np.any(abs(xy - CENTER) > HALF + 1.0e-8):",
        "if not supported(xy, yaw) and np.any(abs(xy - CENTER) > HALF + 1.0e-8):",
    )
    bounds = root / "scripts/produce_wrist/bounds.py"
    edit(
        bounds,
        "import numpy as np",
        "import numpy as np\nfrom scripts.produce_reach21.envelope import extension, outline",
    )
    edit(
        bounds,
        "and np.all(abs(xy - center) <= half + 1.0e-8)",
        "and (np.all(abs(xy - center) <= half + 1.0e-8) or extension(xy))",
    )
    edit(
        bounds,
        "xy = np.column_stack([np.r_[left, right, right], np.r_[y, y[-1], y[0]]])",
        "xy = outline(left, y, right)",
    )
    edit(
        sim / "produce_camera.py",
        "[self.zone], True, (215, 215, 215), 1",
        "[self.zone], True, (240, 220, 0), 2",
    )
    bridge = root / "scripts/student_policy_bridge.py"
    model = digest(root / "outputs/produce_reach21/selected.npz")
    edit(
        bridge,
        'variant="produce_hz200_r20"',
        f'variant="produce_reach_r21", r21_sha256="{model}"',
    )
    edit(
        bridge,
        'workspace="produce_30x30"',
        'workspace="produce_30x30_plus_y_middle", extension_xy_m=[-0.48,-0.36,0.135,0.185]',
    )
    check = sim / "produce_probe_check.py"
    edit(
        check,
        "    traces = run(SCENE)",
        "    from scripts.produce_reach21.preflight import verify_zone\n    verify_zone(new_session())\n    traces = run(SCENE)",
    )
    edit(
        check,
        "    verify_trials(traces)",
        """    for fruit in ("banana", "carrot", "lemon"):
        traces.extend(run({fruit: (-.42, .16, 0.)}))
    verify_trials(traces)""",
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
            .replace("r20 200 Hz", "r21 200 Hz")
            .replace("R20 device-free", "R21 device-free")
        )
    edit(
        sim / "produce_probe_live.py",
        "目标中心须在青框内",
        "目标中心须在青框内（原区加 +Y 中段）",
    )


def build(root=ROOT, base=BASE):
    if digest(base / "speed.sha256") != PRIOR:
        raise ValueError("unexpected r20 package")
    old = verify(base, "speed.sha256")
    new = verify(root, "reach21.sha256") | {Path("reach21.sha256")}
    if old & new:
        raise ValueError("duplicate input")
    for p in sorted(old):
        dst = root / p
        if dst.exists():
            raise FileExistsError(dst)
        dst.parent.mkdir(exist_ok=True, parents=True)
        copy2(base / p, dst)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (root / mesh).symlink_to(
        (base / mesh).resolve(strict=True), target_is_directory=True
    )
    adapt(root)
    manifest = root / "speed.sha256"
    manifest.write_text(
        "".join(f"{digest(root / p)}  {p}\n" for p in sorted(old | new))
    )
    verify(root, "speed.sha256")
    print(digest(manifest))


if __name__ == "__main__":
    build()
