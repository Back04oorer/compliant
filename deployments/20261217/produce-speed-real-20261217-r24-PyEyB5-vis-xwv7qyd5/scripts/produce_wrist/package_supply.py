"""Build a separate RUN-operated r11b package from the verified Legion r11a."""

import shutil
from pathlib import Path

from scripts.produce_wrist.package_r11 import digest, edit, region, verify

BASE = Path.home() / "Brian/produce-speed-real-20261216-r11a"
PIN = "47b527d22183d1c9a788e61e32f813516b81e2c5d9f33a64cee757eca6ae5ed4"
ROOT = Path(__file__).resolve().parents[2]


def adapt(root):
    sim = root / "sim/piper_fast_grasp"
    session = sim / "produce_probe_session.py"
    edit(
        session,
        "class ProbeSession(LiveSession):",
        """from scripts.produce_wrist.supply import Supply


class ProbeSession(Supply, LiveSession):""",
    )
    region(
        session,
        "    def observe(self,",
        "def explain(view,",
        """    @staticmethod
    def describe(view, frames):
        return explain(view, frames)


""",
    )
    edit(session, "未检测到目标，停稳隔离后再补料", "空区等待，禁止伸手")
    speed = sim / "produce_speed_real.py"
    edit(
        speed,
        '            raise RuntimeError("右臂反馈无效、过期或未就绪")',
        """            from scripts.produce_wrist.supply import feedback_error
            raise RuntimeError(feedback_error(state, now))""",
    )
    win = sim / "produce_probe_window.py"
    edit(win, "G start", "RUN auto")
    region(
        win,
        "class Controls:",
        "def window(",
        """from scripts.produce_wrist.supply import handle


def lines(loop, lock):
    if loop.busy:
        state = "连续运行" if loop.auto else "本件后暂停"
        detail = "复查新位姿" if loop.vision.request else "运行中"
    elif not loop.auto:
        state = REASONS.get(loop.reason, loop.reason)
        detail = "已暂停，退出后重新 RUN"
    else:
        state = "自动等待"
        detail = loop.blocker if lock is None else lock.track.uid + " · READY 自动抓取"
    return (f"r11 · 随挥 {loop.cycles} · {state}   P 本件后暂停   S 保持退出",
            "禁止伸手 · " + detail)


""",
    )
    edit(win, "    controls = Controls()\n", "")
    edit(win, "                    controls.last_g = monotonic()\n", "")
    edit(
        win,
        "lines = controls.lines(loop, lock, monotonic())",
        "labels = lines(loop, lock)",
    )
    edit(win, "banner(*lines)", "banner(*labels)")
    edit(win, "controls.handle(", "handle(")
    live = sim / "produce_probe_live.py"
    edit(
        live,
        "    interface = resolve_can(",
        """    from time import monotonic
    loop.arm_run(monotonic())
    interface = resolve_can(""",
    )
    edit(live, "清场且 READY 后按 G 连续抓抛", "RUN 已启动，稳定识别后自动抓抛")
    edit(live, "空区停稳后需重新确认 G。", "空区保持自动等待，仅限隔离区外供料。")
    deploy = root / "scripts/student_deploy.py"
    region(
        deploy,
        '        print("右臂到位并保持。输入 RUN',
        "        while not select.select",
        """        print("右臂到位并保持。r11 隔离区外供料专用，确认人员远离机械臂、飞行及落点区域。输入 RUN 后相机开启，目标稳定即自动抓抛，空区来料自动续抓，禁止伸手。回车退出 > ", end="", flush=True)
""",
    )
    edit(
        deploy,
        "RUN 已确认，等待 FoundationPose 加载完成并打开相机。",
        "RUN 已确认，即将自动抓抛，禁止进入工作区。",
    )
    bridge = root / "scripts/student_policy_bridge.py"
    edit(bridge, 'empty_mode="manual_resume"', 'empty_mode="isolated_auto_wait"')
    edit(bridge, 'variant="produce_wrist_r11"', 'variant="produce_wrist_r11b"')
    edit(bridge, "实验抓取必须通过 N 或 G 启动", "实验抓取必须通过 RUN 启动")
    check = sim / "produce_probe_check.py"
    edit(
        check,
        "    loop = new_session()",
        """    from scripts.produce_wrist.supply import handle
    loop = new_session()
    loop.arm_run(monotonic())""",
    )
    edit(
        check,
        "        for _ in range(4):",
        """        empty = loop.observe(frame(t, []), monotonic(), monotonic(), actor.read_checked(sim.read))
        if handle(loop, empty, monotonic(), 255) or not loop.auto:
            raise RuntimeError("空区等待异常")
        for _ in range(4):""",
    )
    edit(
        check,
        "loop.start(lock, monotonic(), go=i == 0)",
        "handle(loop, lock, monotonic(), 255)",
    )
    edit(
        check,
        "                loop.auto\n",
        "                not loop.auto or not loop.waiting_clear\n",
    )
    edit(
        check,
        '    if loop.auto:\n        raise RuntimeError("空区未暂停")',
        """    if not loop.auto or loop.frames.latest is not None:
        raise RuntimeError("空区未继续等待")
    if handle(loop, None, monotonic(), ord("P")) or loop.auto:
        raise RuntimeError("暂停失效")""",
    )
    for path in (deploy, live, session, win, check):
        path.write_text(path.read_text().replace("r11", "r11b").replace("R11", "R11B"))


def build():
    if digest(BASE / "speed.sha256") != PIN:
        raise ValueError("r11a digest mismatch")
    files = verify(BASE, "speed.sha256")
    new = verify(ROOT, "supply.sha256") | {Path("supply.sha256")}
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
    print("r11b", digest(manifest))


if __name__ == "__main__":
    build()
