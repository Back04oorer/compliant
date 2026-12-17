"""Build a separate package, keeping r19, its hardware checks and M entry intact."""

from pathlib import Path
from shutil import copy2

from scripts.produce_wrist.package_r11 import digest, edit, verify

PIN = "2698290b50b0405f2e7b70dd084fe9583d85fda7a78a90f312ebed361b0a854a"
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent / "produce-speed-real-20261217-r19-1Jglfw"


def update(root):
    sim = root / "sim/piper_fast_grasp"
    session = sim / "produce_probe_session.py"
    edit(
        session,
        "from scripts.produce_directness.runtime import Directness, attach",
        "from scripts.produce_directness.runtime import Directness\nfrom scripts.produce_hz200.runtime import LiveMotor, attach",
    )
    edit(
        session,
        "class MeasuredProbe(Directness,",
        "class MeasuredProbe(LiveMotor, Directness,",
    )
    edit(
        session,
        "joint_sample=self.sample_stamp,",
        "**self.log20,\n                    joint_sample=self.sample_stamp,",
    )
    edit(
        session,
        "r17_decisions=self.decisions_this_tick(),",
        'r17_decisions=[] if self.log20["r20_mid"] else self.decisions_this_tick(),',
    )

    control = sim / "produce_speed_real.py"
    edit(
        control,
        "        track = lock.track",
        "        from scripts.produce_hz200.runtime import HZ, PERIOD\n        track = lock.track",
    )
    edit(control, "control_hz=100", "control_hz=HZ")
    edit(
        control,
        "raw if previous is None else self.velocity_input(raw, previous)",
        "self.velocity_input(raw, previous)",
    )
    edit(
        control,
        "verify_reply(reply, count + 1, target, phase)",
        "verify_reply(reply, count + 1, target, phase)\n                self.accepted(reply)",
    )
    edit(control, "deadline + toss.DT", "deadline + PERIOD")

    bridge = root / "scripts/student_policy_bridge.py"
    model = digest(root / "outputs/produce_hz200/selected.npz")
    edit(
        bridge,
        'variant="produce_directness_r19"',
        f'variant="produce_hz200_r20", reference_hz=100, r20_sha256="{model}"',
    )
    edit(bridge, "control_hz != 100", "control_hz != 200")
    edit(bridge, "self.mit and control_hz == 100)", "self.mit and control_hz == 200)")
    edit(
        bridge,
        "self.mit and control_hz == 100 and",
        "self.mit and control_hz == 200 and",
    )
    edit(bridge, "control_hz=100,", "control_hz=200,")
    edit(bridge, '("mit_sysid_121443_v5", 100)', '("mit_sysid_121443_v5", 200)')
    edit(bridge, "启动 100 Hz MIT", "启动 200 Hz MIT")
    edit(bridge, "接受 100 Hz MIT", "接受 200 Hz MIT")
    edit(
        bridge,
        'ack = self.record("target_accepted", feedback=asdict(state), **request)',
        'ack = self.record("target_accepted", publish_started=sent_at, feedback=asdict(state), **request)',
    )
    mock = root / "scripts/produce_once/bridge_check.py"
    edit(
        mock,
        "policy.enter('mit_sysid_121443_v5', 100, 'run')",
        """policy.enter('mit_sysid_121443_v5', 200, 'run')
    assert policy.fast_close and abs(policy.jaw_step - 0.0008) < 1e-12""",
    )

    live = sim / "produce_probe_live.py"
    edit(
        live,
        "from scripts.produce_directness.runtime import verify_feedback",
        "from scripts.produce_hz200.runtime import verify_feedback",
    )
    check = sim / "produce_probe_check.py"
    edit(
        check,
        "from .produce_refeed_check import SCENE, RefeedBench",
        "from .produce_refeed_check import SCENE\nfrom scripts.produce_hz200.preflight import Simulated",
    )
    edit(
        check,
        """    loop.arm_run(monotonic())
    actor = loop.actor
    sim = RefeedBench(actor.limits)""",
        """    actor = loop.actor
    sim = Simulated(actor.limits)
    with sim.virtual_time():
        return trials(sim, loop, poses, mode, handle)


def trials(sim, loop, poses, mode, handle):
    actor = loop.actor
    monotonic = sim.clock
    loop.arm_run(monotonic())""",
    )
    edit(check, 'kw["action_id"] % 4 == 0', 'kw["action_id"] % 8 == 0')
    side = sim / "produce_side_check.py"
    edit(
        side,
        "        for _ in range(10):\n            mj.mj_step(t.m, t.d)",
        """        for ms in range(5 if getattr(self, 'running', False) else 10):
            if getattr(self, 'running', False):
                self.drive(ms)
            mj.mj_step(t.m, t.d)""",
    )
    for path in (
        session,
        live,
        check,
        sim / "produce_probe_window.py",
        root / "scripts/student_deploy.py",
    ):
        path.write_text(
            path.read_text()
            .replace("r19 ", "r20 200 Hz ")
            .replace("OFFLINE r19", "OFFLINE r20 200 Hz")
            .replace("r19，", "r20 200 Hz，")
            .replace("R19 ", "R20 ")
        )


def build(root=ROOT, base=BASE):
    if digest(base / "speed.sha256") != PIN:
        raise ValueError("unexpected r19 package")
    old = verify(base, "speed.sha256")
    new = verify(root, "hz200.sha256") | {Path("hz200.sha256")}
    if old & new:
        raise ValueError("overlapping inputs")
    for p in old:
        target = root / p
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(exist_ok=True, parents=True)
        copy2(base / p, target)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (root / mesh).symlink_to(
        (base / mesh).resolve(strict=True), target_is_directory=True
    )
    update(root)
    manifest = root / "speed.sha256"
    manifest.write_text(
        "".join(f"{digest(root / p)}  {p}\n" for p in sorted(old | new))
    )
    verify(root, "speed.sha256")
    print(digest(manifest))


if __name__ == "__main__":
    build()
