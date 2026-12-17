"""Record nominal trials, then replay the same MuJoCo states in slow motion."""

import json
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim.piper_fast_grasp.produce_side import NAMES, OUT, Side

from .bench import Bench
from .evaluate import angle

POSES = [[-0.39, -0.035, 0.21], [-0.355, 0.055, 2.95], [-0.37, -0.038, -0.19]]
LABELS = {"banana": "香蕉", "carrot": "胡萝卜", "lemon": "柠檬"}
W, H = 960, 510
INK = "#102932"
SEA = "#7DE6D2"


def record():
    bench = Bench()
    bench.a = Side.trained()
    clips = []
    start = None
    for name, pose in zip(NAMES, POSES):
        frames = []

        def capture(t, phase, row, name=name, frames=frames):
            point = t.d.body(name).xipos.copy() if row["release"] else None
            frames.append((t.d.qpos.copy(), point, row["landed"]))

        row = bench.run(name, 0, pose=pose, initial=start, capture=capture)
        if row["hit"] or not row["landed"]:
            raise RuntimeError(row)
        start = bench.end
        clips.append((bench.models[name, 0, False], frames, row))
    (OUT / "preview.json").write_text(json.dumps([c[2] for c in clips], indent=2))
    return clips


def dot(scene, point, size):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_SPHERE,
        np.full(3, size),
        np.array(point),
        np.eye(3).ravel(),
        np.array([1.0, 0.94, 0.72, 1.0], dtype=np.float32),
    )
    geom.emission = 0.7
    scene.ngeom += 1


def render(t, frames, row, slow):
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.35, -0.405, 0.24]
    cam.azimuth, cam.distance, cam.elevation = 165, 1.36, -19
    moment = next(i for i, (_, p, _) in enumerate(frames) if p is not None)
    impact = next(i for i, (_, _, landed) in enumerate(frames) if landed)
    indices = (
        range(max(0, moment - 13), impact + 1) if slow else range(0, len(frames), 4)
    )
    with mj.Renderer(t.m, height=H, width=W) as renderer:
        for i in indices:
            t.d.qpos[:] = frames[i][0]
            mj.mj_forward(t.m, t.d)
            renderer.update_scene(t.d, cam)
            if moment <= i:
                dot(renderer.scene, row["origin"], 0.006)
                for _, p, _ in frames[moment + 1 : min(i, impact) : 2]:
                    if p is not None:
                        dot(renderer.scene, p, 0.0037)
                if i >= impact:
                    dot(renderer.scene, row["impact"], 0.006)
            yield Image.fromarray(renderer.render())


def movie():
    clips = record()
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-"
    title = ImageFont.truetype(font + "Bold.ttc", 23, index=2)
    normal = ImageFont.truetype(font + "Regular.ttc", 19, index=2)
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
        f"{W}x{H + 106}",
        "-r",
        "25",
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
        str(OUT / "side.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for slow in (False, True):
            for j, (t, frames, row) in enumerate(clips):
                panel = Image.new("RGB", (W, H + 106), INK)
                draw = ImageDraw.Draw(panel)
                label = LABELS[row["name"]]
                draw.text(
                    (24, 26),
                    f"{j + 1:02d}   {label}    /    −Y  横抛",
                    font=title,
                    fill="white",
                    anchor="lm",
                )
                speed = "0.25×   离手回放" if slow else "1×   连续抓抛"
                draw.text(
                    (W - 24, 26),
                    "MuJoCo   ·   PPO    |    " + speed,
                    font=normal,
                    fill=SEA,
                    anchor="rm",
                )
                stats = f"水平飞行  {100 * row['distance']:.1f} cm      离手后上升  {100 * row['rise']:.1f} cm      出手角  {angle(row):+.1f}°"
                draw.text((24, H + 78), stats, font=normal, fill="white", anchor="lm")
                draw.text(
                    (W - 24, H + 78),
                    "←  原接料盘方向",
                    font=normal,
                    fill=SEA,
                    anchor="rm",
                )
                for frame in render(t, frames, row, slow):
                    panel.paste(frame, (0, 53))
                    encoder.stdin.write(panel.tobytes())
                if slow:
                    for _ in range(10):
                        encoder.stdin.write(panel.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    movie()
