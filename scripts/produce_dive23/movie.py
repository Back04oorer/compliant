"""Side by side, synchronized to arm start. Same fruit seeds as the r22 movie."""

import subprocess
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_coast22 import movie as ref

from . import bench as d

FPS = 40
W, H = 720, 496


def capture(task, w):
    def trial(arg):
        return d.run((arg[0], w, None, arg[1]))

    with patch.object(d.b, "run", trial):
        clip = ref.capture(task, d.COAST)
    a = d.b.s.smooth.actor
    clip.stamp = (
        clip.stamp
        - clip.stamp[0]
        + 0.001 * (a.actual_samples[1][0] - a.actual_samples[0][0])
    )
    t = clip.r["timing"]
    assert not clip.r["retries"]
    clip.down = t["reach"] * 0.001
    clip.squeeze = clip.down + t["down"] * 0.001
    clip.probe = t["pick"] * 0.001
    clip.release_at = clip.stamp[len(a.applied) - 123] + clip.release
    return clip


def draw(renderer, clips, sec):
    im = Image.new("RGB", ref.SIZE, ref.BG)
    pen = ImageDraw.Draw(im)
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.29, -0.22, 0.232]
    cam.azimuth, cam.distance, cam.elevation = 27, 1.16, -16
    for i, c in enumerate(clips):
        ox = i * (W + 8)
        color = ref.COLORS[i]

        def text(x, y, s, size=20, fill="white", anchor="lm", bold=False, ox=ox):
            pen.text(
                (x + ox, y), s, font=ref.font(size, bold), fill=fill, anchor=anchor
            )

        idx = int(np.argmin(abs(c.stamp - sec)))
        t = c.t
        t.d.qpos[:] = c.q[idx]
        mj.mj_forward(t.m, t.d)
        renderer.update_scene(t.d, cam)
        im.paste(Image.fromarray(renderer.render()), (ox, 60))
        text(22, 30, ("r22   原下探", "r23   下探提速")[i], 25, color, bold=True)
        text(698, 30, ref.FRUITS[c.r["name"]] + "   /   MuJoCo  1×", 20, anchor="rm")
        status = ["接近", "下探", "合爪", "试提与抛出", "随挥回收"]
        k = int(np.searchsorted([c.down, c.squeeze, c.probe, c.release_at], sec))
        text(24, 594, status[k], 21, color, bold=True)
        text(24, 648, "下探用时", 18, ref.MUTED)
        text(
            24,
            696,
            "—" if sec < c.down else f"{1000 * (min(sec, c.squeeze) - c.down):.0f} ms",
            29,
            color,
            bold=True,
        )
        text(205, 592, "夹爪中心高度  /  cm", 17, ref.MUTED)
        text(690, 592, "下探开始后  /  ms", 17, ref.MUTED, anchor="rm")

        def pt(s, h, ox=ox):
            return (ox + 224 + s * 450, 708 - min(h, 0.18) * 530)

        for j in [0, 8, 16]:
            pen.line([pt(0, j * 0.01), pt(1, j * 0.01)], fill="#325063", width=1)
            text(211, pt(0, j * 0.01)[1], str(j), 16, ref.MUTED, "rm")
        for ms in range(0, 1001, 200):
            text(224 + ms * 0.45, 729, str(ms), 15, ref.MUTED, "mm")
        ts = np.linspace(0, 1, 201)
        pts = [
            pt(s, h)
            for s, h in zip(ts, np.interp(ts + c.down, c.stamp, c.p[:, 2]), strict=True)
        ]
        pen.line(pts, fill="#486273", width=3)
        j = min(200, int((sec - c.down) * 200))
        if j >= 0:
            if j:
                pen.line(pts[: j + 1], fill=color, width=4)
            x, y = pts[j]
            pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
    return im


def render(weights, preview):
    d.b.init("holdout")
    tasks = ref.test_cases()
    enc = None
    if not preview:
        enc = subprocess.Popen(
            [
                ".venv-lift/bin/ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1448x750",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-threads",
                "4",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(d.OUT / "r23.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for i in ref.pick():
            clips = [capture(tasks[i], w) for w in [None, weights]]
            print(i, [c.r["timing"]["down"] for c in clips], flush=True)
            m = clips[0].t.m
            m.vis.global_.offwidth = W
            m.vis.global_.offheight = H
            m.vis.quality.offsamples = 4
            with mj.Renderer(m, height=H, width=W) as renderer:
                if preview:
                    for j, sec in enumerate(
                        (clips[0].down + 0.22, clips[0].release_at + 0.15)
                    ):
                        draw(renderer, clips, sec).save(d.OUT / f"check{j}.png")
                    return
                for sec in np.arange(
                    0, max(c.stamp[-1] for c in clips) + 0.23, 1 / FPS
                ):
                    enc.stdin.write(draw(renderer, clips, sec).tobytes())
    finally:
        if enc:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("encoding failed")


if __name__ == "__main__":
    with np.load(d.OUT / (sys.argv[1] + ".npz")) as cp:
        render(cp["w"], "--preview" in sys.argv)
