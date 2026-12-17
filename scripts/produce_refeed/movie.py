"""Replay a single three-prop MuJoCo episode with no cut or arm reset."""

import subprocess
from time import monotonic

import mujoco as mj
from PIL import Image, ImageDraw

from scripts.produce_arc65.movie import BG, DIM, LABELS, dot, font
from sim.piper_fast_grasp.produce_refeed_check import (
    SCENE,
    LiveRefeed,
    PickLoop,
    RefeedBench,
)

from .diagnose import OUT

W, H = 1024, 540
FPS = 25
MINT = "#82E8CE"


def episode():
    actor = LiveRefeed.trained()
    sim = RefeedBench(actor.limits)
    sim.setup(SCENE)
    loop = PickLoop()
    t = sim.table
    frames = []
    step = t.advance
    trail = []

    def sample():
        step()
        if sim.origin is not None and sim.impact is None:
            trail.append(t.d.body(sim.name).xipos.copy())
        if sim.events[-1] == "hold":
            label = "保持并复查"
        elif sim.origin is not None:
            label = "离手"
        elif sim.targets[-1]["phase"] == "swing":
            label = "起摆"
        elif actor.started_z is not None:
            label = "合爪确认"
        elif sim.targets[-1]["phase"] in ("approach", "transfer"):
            label = "接近" if loop.cycles == 0 else "转向下一件"
        else:
            label = "张爪下降"
        frames.append((t.d.qpos.copy(), sim.name, label, tuple(trail)))

    t.advance = sample
    for i, name in enumerate(SCENE):
        sim.see(loop)
        choice = loop.take(i == 0, monotonic())
        assert choice and choice[0].name == name
        trail.clear()
        sim.run_pick(actor, loop, choice)
    sim.see(loop)
    assert not loop.auto and "EMPTY" in loop.status and loop.cycles == 3
    for _ in range(85):
        t.tick(*sim.hold)
        frames[-1] = (t.d.qpos.copy(), None, "空区暂停", ())
    return t, frames


def movie():
    t, frames = episode()
    t.m.vis.global_.offwidth = W
    t.m.vis.global_.offheight = H
    for i, n in enumerate(t.names):
        if n.startswith("tray_"):
            t.m.geom_rgba[i, 3] = 0
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.35, -0.395, 0.18]
    cam.azimuth, cam.distance, cam.elevation = 173, 1.24, -18
    detail = mj.MjvCamera()
    detail.lookat[:] = [-0.37, -0.015, 0.085]
    detail.azimuth, detail.distance, detail.elevation = 6, 0.58, -35
    heading, normal = font(24, True), font(21)
    size = W + 504, H + 112
    cmd = [
        ".venv-lift/bin/ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{size[0]}x{size[1]}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(OUT / "loop_detail.mp4"),
    ]
    with (
        mj.Renderer(t.m, height=H, width=W) as renderer,
        mj.Renderer(t.m, height=H, width=500) as inset,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for i in range(0, len(frames), 100 // FPS):
            qpos, name, label, trail = frames[i]
            t.d.qpos[:] = qpos
            mj.mj_forward(t.m, t.d)
            renderer.update_scene(t.d, cam)
            for p in trail[::2]:
                dot(renderer.scene, p, 0.004)
            frame = Image.new("RGB", size, BG)
            frame.paste(Image.fromarray(renderer.render()), (0, 56))
            inset.update_scene(t.d, detail)
            frame.paste(Image.fromarray(inset.render()), (W + 4, 56))
            draw = ImageDraw.Draw(frame)
            draw.text((W + 26, 27), "抓取区近景", font=heading, fill=MINT, anchor="lm")
            draw.text(
                (size[0] - 22, 27), "对侧视角", font=normal, fill=DIM, anchor="rm"
            )
            draw.text(
                (22, 27),
                "r8    /    一次 G，连续抓抛",
                font=heading,
                fill="white",
                anchor="lm",
            )
            draw.text(
                (W - 22, 27),
                "MuJoCo 仿真     1×     100 Hz",
                font=normal,
                fill=DIM,
                anchor="rm",
            )
            for j, n in enumerate(SCENE):
                draw.text(
                    (22 + j * 172, H + 82),
                    f"0{j + 1}    {LABELS[n]}",
                    font=heading,
                    fill=MINT if n == name else DIM,
                    anchor="lm",
                )
            draw.text(
                (size[0] - 22, H + 82),
                f"{label}      {i / 100:04.2f} s",
                font=normal,
                fill=MINT,
                anchor="rm",
            )
            enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("video encode failed")


if __name__ == "__main__":
    movie()
