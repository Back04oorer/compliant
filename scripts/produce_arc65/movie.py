"""Synchronous r6 vs. low arc with measured MuJoCo COM trails and tip speeds."""

import json
import subprocess
import sys
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.produce_side.bench import Bench
from scripts.produce_side.movie import LABELS, POSES, dot
from sim.piper_fast_grasp.produce_arc65 import OUT, LowArc
from sim.piper_fast_grasp.produce_side import NAMES, Side

W, H = 720, 406
SIZE = (2 * W + 4, H + 206)
BG = "#0B2029"
DIM = "#B0C6CE"
COLORS = ("#FFC884", "#64E7CC")
LABEL = {
    "approach": "靠近",
    "transfer": "转向下一件",
    "settle": "停稳",
    "descend": "下降",
    "close": "合爪",
    "swing": "起摆",
    "hold": "保持",
}


def font(size, bold=False):
    style = "Bold" if bold else "Regular"
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + style + ".ttc", size, index=2
    )


def record(actor):
    b = Bench()
    b.a = actor
    start = None
    clips = []
    for name, pose in zip(NAMES, POSES):
        frames = []

        def capture(t, phase, r, name=name, frames=frames):
            point = t.d.body(name).xipos.copy() if r["release"] else None
            frames.append(
                (
                    t.d.qpos.copy(),
                    point,
                    r["landed"],
                    t.d.site_xpos[t.tip].copy(),
                    phase,
                )
            )

        r = b.run(name, 0, initial=start, pose=pose, capture=capture, measure=True)
        if r["hit"] or not r["landed"]:
            raise RuntimeError(r)
        start = b.end
        release = next(i for i, f in enumerate(frames) if f[1] is not None)
        impact = next(i for i, f in enumerate(frames) if f[2])
        speed = np.linalg.norm(
            np.gradient([f[3] for f in frames], 0.01, axis=0), axis=1
        )
        clips.append(
            SimpleNamespace(
                t=b.models[name, 0, False],
                r=r,
                frames=frames,
                release=release,
                impact=impact,
                speed=speed,
            )
        )
    return clips


def render(clip, indices):
    t = clip.t
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.35, -0.39, 0.235]
    cam.azimuth, cam.distance, cam.elevation = 178, 1.27, -8
    with mj.Renderer(t.m, height=H, width=W) as renderer:
        for i in sorted(set(indices)):
            t.d.qpos[:] = clip.frames[i][0]
            mj.mj_forward(t.m, t.d)
            renderer.update_scene(t.d, cam)
            if i >= clip.release:
                dot(renderer.scene, clip.r["origin"], 0.006)
                for f in clip.frames[clip.release + 1 : min(i, clip.impact) : 2]:
                    if f[1] is not None:
                        dot(renderer.scene, f[1], 0.004)
                if i >= clip.impact:
                    dot(renderer.scene, clip.r["impact"], 0.006)
            yield i, Image.fromarray(renderer.render())


def compose(pair, slow, j, check=False):
    panel = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(panel)
    title = font(25, True)
    normal = font(20)
    small = font(17)
    speed = "0.25×   离手对齐" if slow else "1×   同步起步"
    draw.text(
        (22, 28),
        f"0{j + 1}    {LABELS[pair[0].r['name']]}     /     {speed}",
        font=title,
        fill="white",
        anchor="lm",
    )
    draw.text(
        (SIZE[0] - 22, 28),
        "←  原接料盘方向     ·     质心轨迹     ·     MuJoCo  仿真",
        font=normal,
        fill=DIM,
        anchor="rm",
    )

    def timeline(c):
        if check:
            return [c.impact]
        return (
            list(range(c.release - 18, c.impact + 1))
            if slow
            else list(range(0, len(c.frames), 4))
        )

    ts = [timeline(c) for c in pair]
    buffers = [dict(render(c, indices)) for c, indices in zip(pair, ts)]
    for step in range(max(map(len, ts)) + (12 if slow else 0)):
        for side, c in enumerate(pair):
            r = c.r
            x = side * (W + 4)
            i = ts[side][min(step, len(ts[side]) - 1)]
            phase = LABEL[c.frames[i][-1]]
            if i >= c.release:
                phase = "落下" if i >= c.impact else "飞行"
            accent = COLORS[side]
            draw.rectangle((x, 57, x + W - 1, SIZE[1]), fill="#112C38")
            label = "新版   低弧线" if side else "r6   横抛"
            draw.text((x + 20, 80), label, font=title, fill=accent, anchor="lm")
            timestamp = (
                f"{(i - c.release) * 10:+d} ms" if slow else f"{(i + 1) * 0.01:.2f} s"
            )
            draw.text(
                (x + W - 20, 80),
                phase + "    " + timestamp,
                font=normal,
                fill="white",
                anchor="rm",
            )
            panel.paste(buffers[side][i], (x, 104))
            caption = f"起摆前  {r['pick_s']:.2f} s      飞行距离  {100 * r['distance']:.1f} cm      离手再升  {100 * r['rise']:.1f} cm"
            draw.text(
                (x + 20, H + 131), caption, font=normal, fill="white", anchor="lm"
            )
            y = H + 192
            draw.text(
                (x + 20, y - 15),
                f"末端  {c.speed[i]:.2f} m/s",
                font=small,
                fill=DIM,
                anchor="lm",
            )
            points = [(x + 176 + k * 2.25, y - v * 14) for k, v in enumerate(c.speed)]
            draw.line([points[0][0], y, x + W - 20, y], fill="#395664")
            draw.line(points, fill="#60808A", width=2)
            if i:
                draw.line(points[: i + 1], fill=accent, width=3)
            u, v = points[i]
            draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=accent)
        yield panel


def main(check):
    pairs = list(zip(record(Side.trained()), record(LowArc.trained())))
    data = [[c.r for c in pair] for pair in pairs]
    (OUT / "preview.json").write_text(json.dumps(data, indent=2))
    for pair in pairs:
        for c in pair:
            print(
                c.r["name"],
                c.r["recontact"],
                c.r["distance"],
                c.r["rise"],
                c.r["pick_s"],
                len(c.frames),
                c.speed.max(),
                flush=True,
            )
    if check:
        for j, pair in enumerate(pairs):
            next(compose(pair, True, j, True)).save(OUT / f"frame{j}.png")
        return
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
        f"{SIZE[0]}x{SIZE[1]}",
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
        str(OUT / "compare.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for slow in (False, True):
            for j, pair in enumerate(pairs):
                print("render", slow, j, flush=True)
                for frame in compose(pair, slow, j):
                    encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("encoding failed")


if __name__ == "__main__":
    main("--check" in sys.argv)
