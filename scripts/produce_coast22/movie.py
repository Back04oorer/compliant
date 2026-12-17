"""Paired actual MuJoCo states at original timing and at quarter speed."""

import json
import subprocess
import sys
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import savgol_filter

from . import bench as b
from .measure import OUT
from .separation import policy, test_cases

W, H = 720, 496
SIZE = (1448, 750)
BG = "#0D1D29"
MUTED = "#BED1DA"
COLORS = ["#FFC281", "#61E6CB"]
FRUITS = {"banana": "香蕉", "carrot": "胡萝卜", "lemon": "柠檬"}


@lru_cache
def font(n, bold=False):
    key = "Bold" if bold else "Regular"
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + key + ".ttc", n, index=2
    )


def pick():
    a, c = [json.loads((OUT / f"late_{k}.json").read_text()) for k in ("r21", "r22")]
    for name in FRUITS:
        pool = [
            i
            for i, r in enumerate(a)
            if r["name"] == name
            and r["profile"] == "recorded"
            and r["ok"]
            and c[i]["ok"]
            and not r["retries"]
            and r["y"] < 0.135
            and r["post"]["open_duration"] < 0.76
        ]

        def summary(i):
            return [
                a[i]["post"]["dip"],
                c[i]["post"]["dip"],
                a[i]["post"]["brake"],
                c[i]["post"]["brake"],
                a[i]["distance"],
            ]

        vals = np.asarray([summary(i) for i in pool])
        dif = (vals - np.median(vals, axis=0)) / [0.05, 0.12, 4, 4, 0.15]
        yield pool[int(np.argmin((dif**2).sum(1)))]


def capture(task, weights):
    frames = []
    orig = b.s.bench.physics.Bench.run

    def record(self, *args, **kwargs):
        hook = kwargs["capture"]

        def sample(t, phase, row):
            hook(t, phase, row)
            frames.append(
                (
                    t,
                    t.d.time,
                    t.d.qpos.copy(),
                    phase,
                    t.d.site_xpos[t.tip].copy(),
                    row["release"],
                )
            )

        return orig(self, *args, **dict(kwargs, capture=sample))

    with patch.object(b.s.bench.physics.Bench, "run", record):
        r = b.run((task, weights, None))
    assert r["ok"], (r["seed"], r["fault"])
    n = len(b.s.smooth.actor.applied)
    stamp = np.array([f[1] for f in frames])
    stamp -= stamp[n - 123]
    pos = np.array([f[4] for f in frames])
    times = np.arange(0, stamp[n - 1], 0.005)
    p = np.stack([np.interp(times, stamp, col) for col in pos.T], axis=1)
    speed = np.linalg.norm(
        savgol_filter(p, 11, 3, deriv=1, delta=0.005, axis=0), axis=1
    )
    release = next(k for k in range(n - 1, 0, -1) if not frames[k][5]) + 1
    print(
        r["name"],
        r["seed"],
        r["profile"],
        "release",
        stamp[release],
        "s",
        r["post"]["dip"],
        flush=True,
    )
    return SimpleNamespace(
        t=frames[0][0],
        q=[f[2] for f in frames],
        p=pos,
        times=times,
        speed=speed,
        stamp=stamp,
        release=stamp[release],
        r=r,
    )


def trail(scene, p, q, color):
    g = scene.geoms[scene.ngeom]
    rgb = np.array(
        [int(color[i : i + 2], 16) / 255.0 for i in [1, 3, 5]] + [0.95],
        dtype=np.float32,
    )
    mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.ones(3), p, np.eye(3).ravel(), rgb)
    mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.0022, p, q)
    g.emission = 0.5
    scene.ngeom += 1


def draw(pair, renderer, sec, slow):
    im = Image.new("RGB", SIZE, BG)
    pen = ImageDraw.Draw(im)
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.36, -0.245, 0.375] if slow else [-0.30, -0.31, 0.305]
    cam.azimuth, cam.distance, cam.elevation = 165, (1.075 if slow else 1.32), -19
    for i, clip in enumerate(pair):
        off = i * (W + 8)
        t = clip.t
        col = COLORS[i]
        ix = int(np.argmin(abs(clip.stamp - sec)))
        t.d.qpos[:] = clip.q[ix]
        mj.mj_forward(t.m, t.d)
        renderer.update_scene(t.d, cam)
        if sec > 0:
            start = int(np.searchsorted(clip.stamp, 0))
            for j in range(start, ix, 3):
                trail(renderer.scene, clip.p[j], clip.p[min(ix, j + 3)], col)
        im.paste(Image.fromarray(renderer.render()), (off, 60))

        def text(x, y, label, size=19, fill=MUTED, anchor="lm", bold=False, off=off):
            pen.text(
                (off + x, y), label, font=font(size, bold), fill=fill, anchor=anchor
            )

        text(22, 29, ("r21   原随挥", "r22   惯性随挥")[i], 25, col, bold=True)
        text(
            W - 20,
            30,
            FRUITS[clip.r["name"]] + "   /   MuJoCo   " + ("0.25×" if slow else "1×"),
            20,
            "white",
            "rm",
        )
        text(22, 589, "夹爪末端速度", 20, "white")
        text(22, 625, "张爪后", 17)
        text(
            22,
            660,
            "—" if sec < 0 else f"{1000 * max(0, min(sec, clip.times[-1])):.0f} ms",
            23,
            col,
        )
        text(
            22,
            701,
            "—" if sec < 0 else f"{np.interp(sec, clip.times, clip.speed):.2f} m/s",
            21,
            "white",
        )
        left = off + 210
        width = 472

        def pt(x, y, left=left, width=width):
            return (left + width * x / 0.8, 708 - y * 51)

        for y in (0, 1, 2):
            pen.line([pt(0, y), pt(0.8, y)], fill="#365060", width=1)
            text(192, 708 - y * 51, str(y), 16, anchor="rm")
        for ms in (0, 200, 400, 600, 800):
            x = pt(ms * 0.001, 0)[0]
            text(x - off, 728, str(ms), 15, anchor="mm")
        text(210, 579, "张爪请求", 16)
        text(682, 579, "时间  /  ms", 16, anchor="rm")
        trace = [pt(x, y) for x, y in zip(clip.times, clip.speed, strict=True)]
        pen.line(trace, fill="#45606F", width=3)
        if sec >= 0:
            j = min(len(trace) - 1, int(sec / 0.005))
            if j:
                pen.line(trace[: j + 1], fill=col, width=4)
            x, y = trace[j]
            pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill=col)
    return im


def render(preview):
    b.init("holdout")
    w = policy()
    jobs = test_cases()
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
                "40",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(OUT / "r22.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for i in pick():
            pair = [capture(jobs[i], x) for x in (None, w)]
            m = pair[0].t.m
            m.vis.global_.offwidth = W
            m.vis.global_.offheight = H
            m.vis.quality.offsamples = 4
            name = pair[0].r["name"]
            with mj.Renderer(m, height=H, width=W) as renderer:
                if preview:
                    for ts, slow in [(0.0, False), (0.33, True), (0.59, True)]:
                        draw(pair, renderer, ts, slow).save(OUT / f"frame_{ts}.png")
                    return
                for slow in (False, True):
                    if slow and name == "lemon":
                        continue
                    first = -0.14 if slow else pair[0].stamp[0]
                    end = pair[0].stamp[-1] + (0.07 if slow else 0.24)
                    for sec in np.arange(first, end, 0.00625 if slow else 0.025):
                        enc.stdin.write(draw(pair, renderer, sec, slow).tobytes())
    finally:
        if enc is not None:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("encoding failed")


if __name__ == "__main__":
    render("--preview" in sys.argv)
