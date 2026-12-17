"""Paired 1x MuJoCo frames and 5 ms samples of the most active joint."""

import subprocess
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_arc65.movie import font
from scripts.produce_sweep.movie import STAGE

from . import bench as b


def capture(task, config):
    frames = []
    original = b.physics.Bench.run

    def record(self, *args, **kwargs):
        hook = kwargs["capture"]

        def collect(t, phase, row):
            hook(t, phase, row)
            frames.append(
                (t, t.d.qpos.copy(), phase, t.d.ctrl[:7].copy(), t.d.qpos[t.pos].copy())
            )

        return original(self, *args, **dict(kwargs, capture=collect))

    with patch.object(b.physics.Bench, "run", record):
        result = b.run((task, b.CONFIG[config]))
    assert result["ok"]
    return frames[: result["n"]], result


def show(task, enc, title):
    data = [capture(task, k) for k in ("base", "split")]
    t = data[0][0][0][0]
    m, d = t.m, t.d
    m.vis.global_.offwidth = 720
    m.vis.global_.offheight = 496
    m.vis.quality.offsamples = 4
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.31, -0.29, 0.22]
    cam.azimuth, cam.distance, cam.elevation = 16, 1.23, -22
    dark = "#0C1C28"
    font1, font2 = font(24, True), font(18)
    n = max(len(x) for x, r in data)
    qs = [np.rad2deg(np.stack([f[3] for f in x])) for x, r in data]
    axis = np.argmax(np.ptp(qs[0], axis=0))
    with mj.Renderer(m, height=496, width=720) as renderer:
        for step in range(0, n + 55, 5):
            im = Image.new("RGB", (1448, 748), dark)
            pen = ImageDraw.Draw(im)
            for side, (frames, r) in enumerate(data):
                off = 728 * side
                color = ("#FFBD74", "#64ECD0")[side]
                ix = min(step, len(frames) - 1)
                _, q, phase, _, _ = frames[ix]
                d.qpos[:] = q
                mj.mj_forward(m, d)
                renderer.update_scene(d, cam)
                im.paste(Image.fromarray(renderer.render()), (off, 64))
                pen.text(
                    (off + 22, 32),
                    f"{100 * (side + 1)} Hz    /    {title}",
                    font=font1,
                    fill=color,
                    anchor="lm",
                )
                pen.text(
                    (off + 698, 32),
                    "MuJoCo    1×",
                    font=font2,
                    fill="white",
                    anchor="rm",
                )
                label = STAGE.get(phase, phase) if step < len(frames) else "完成"
                if phase == "swing" and len(frames) - ix <= 54:
                    label = "抛后缓收" if step < len(frames) else "完成"
                pen.text((off + 20, 590), label, font=font1, fill="white", anchor="lm")
                pen.text(
                    (off + 698, 590),
                    f"{(ix + 1) * 0.005:.2f} s    /    抛距 {100 * r['distance']:.1f} cm",
                    font=font2,
                    fill="#C2DBE7",
                    anchor="rm",
                )
                pen.text(
                    (off + 22, 636),
                    f"J{axis + 1} 目标角度",
                    font=font2,
                    fill=color,
                    anchor="lm",
                )
                pen.text(
                    (off + 22, 673),
                    "近 120 ms",
                    font=font2,
                    fill="#ABC8DC",
                    anchor="lm",
                )
                pen.text(
                    (off + 22, 710), "每格 5°", font=font2, fill="#ABC8DC", anchor="lm"
                )
                for y in (629, 651, 673, 695, 717):
                    pen.line((off + 176, y, off + 694, y), fill="#204356")
                x = qs[side][max(ix - 24, 0) : ix + 1, axis]
                y = 673 - (x - x.mean()) * 4.4
                path = []
                for k, value in enumerate(y):
                    px = off + 694 - 21 * (len(y) - 1 - k)
                    if path:
                        path.append((px, path[-1][1]))
                    path.append((px, float(value)))
                if len(path) > 1:
                    pen.line(path, fill=color, width=3)
                pen.rectangle(
                    (off, 744, off + int(719 * min(1, step / n)), 747), fill=color
                )
            enc.stdin.write(im.tobytes())


if __name__ == "__main__":
    b.init()
    first = b.base.cases(600, 133061, 202500000, 0.15)[0]
    retry = b.base.shifted(122121, 203500000, 2)[0]
    args = [
        ".venv-lift/bin/ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1448x748",
        "-r",
        "40",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(b.OUT / "hz.mp4"),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        show(first, enc, "香蕉抓抛")
        show(retry, enc, "胡萝卜偏移重抓")
    if enc.returncode:
        raise RuntimeError("encoding failed")
