"""MuJoCo replay of actual paired poses. No change to simulated actuator commands."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_coast22 import movie as ref

from . import bench as b
from .report import matched

W, H, FPS = 720, 496, 30


def examples():
    data = matched(["new"], "r24")
    for name in ("banana", "carrot"):
        options = {}
        for i, rows in enumerate(zip(*data)):
            if not all(
                len(r) == 2 and r[1]["ok"] and not r[1]["retries"] for r in rows
            ):
                continue
            first, second = rows[0]
            if (
                first["profile"] != "recorded"
                or first["name"] != name
                or second["name"] == name
            ):
                continue
            options[i] = [
                v
                for r, q in rows
                for v in (
                    r["post"]["offset"],
                    r["post"]["stop"][2],
                    q["approach"],
                    q["timing"]["pick"] * 0.001,
                )
            ]
        mat = np.array(list(options.values()))
        dist = (mat - np.median(mat, axis=0)) / np.maximum(mat.std(axis=0), 0.01)
        yield list(options)[np.argmin(np.sum(dist**2, axis=1))]


def capture(task, w):
    phy = b.d.b.s.bench.physics
    orig = phy.Bench.run
    clips = []

    def record(self, *args, **kwargs):
        hook = kwargs["capture"]
        frames = []

        def sample(t, phase, row):
            hook(t, phase, row)
            frames.append((t, t.d.time, t.d.qpos.copy(), t.d.site_xpos[t.tip].copy()))

        result = orig(self, *args, **dict(kwargs, capture=sample))
        a = b.d.b.s.smooth.actor
        stamp = np.array([f[1] for f in frames])
        if not clips:
            stamp -= stamp[len(a.applied) - 123]
        else:
            stamp -= (
                stamp[0]
                - clips[0].stamp[-1]
                - (a.actual_samples[1][0] - a.actual_samples[0][0]) * 0.001
            )
        clips.append(
            SimpleNamespace(
                t=frames[0][0],
                stamp=stamp,
                q=[f[2] for f in frames],
                p=np.array([f[3] for f in frames]),
            )
        )
        return result

    with patch.object(phy.Bench, "run", record):
        r, q = b.trial((task, w, None))
    assert r["ok"] and q["ok"] and not q["retries"]
    return clips, r, q


def draw(renderer, pair, sec):
    im = Image.new("RGB", ref.SIZE, ref.BG)
    pen = ImageDraw.Draw(im)
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.32, -0.15, 0.31]
    cam.azimuth, cam.distance, cam.elevation = 16, 1.25, -22
    for i, ((a, c), r, q) in enumerate(pair):
        off = i * (W + 8)
        color = ref.COLORS[i]

        def text(x, y, s, size=19, fill=ref.MUTED, anchor="lm", bold=False, off=off):
            pen.text(
                (off + x, y), s, font=ref.font(size, bold), fill=fill, anchor=anchor
            )

        handoff = a.stamp[-1]
        probe = handoff + q["timing"]["pick"] * 0.001
        phase = (
            "抛出"
            if sec < 0
            else "随挥回收"
            if sec < handoff
            else "接近与下探"
            if sec < probe
            else "试提"
        )
        clip = c if sec > handoff else a
        t = clip.t
        idx = int(np.argmin(abs(clip.stamp - sec)))
        t.d.qpos[:] = clip.q[idx]
        mj.mj_forward(t.m, t.d)
        renderer.update_scene(t.d, cam)
        theta = np.linspace(0, 2 * np.pi, 25)
        ring = np.column_stack(
            [
                b.CENTER[0] + 0.018 * np.cos(theta),
                b.CENTER[1] + 0.018 * np.sin(theta),
                np.full(len(theta), 0.006),
            ]
        )
        for j in range(len(ring) - 1):
            ref.trail(renderer.scene, ring[j], ring[j + 1], "#FFFFFF")
        if sec >= handoff:
            end = r["post"]["stop"]
            for z in np.arange(0.008, end[2] - 0.014, 0.026):
                pt = np.array([*end[:2], z])
                ref.trail(renderer.scene, pt, pt + [0, 0, 0.011], color)
        for part, shade, begin, end in (
            (a, color, 0, min(sec, handoff)),
            (c, "#DCF0FF", handoff, min(sec, probe)),
        ):
            start = int(np.searchsorted(part.stamp, begin))
            last = min(len(part.p) - 1, int(np.searchsorted(part.stamp, end)))
            for k in range(start, last, 3):
                ref.trail(renderer.scene, part.p[k], part.p[min(last, k + 3)], shade)
        im.paste(Image.fromarray(renderer.render()), (off, 60))
        text(24, 30, ("r23   原随挥", "r24   高位回收")[i], 25, color, bold=True)
        text(
            W - 22,
            30,
            f"{ref.FRUITS[r['name']]} → {ref.FRUITS[q['name']]}    /    MuJoCo  1×",
            19,
            "white",
            "rm",
        )
        text(24, 590, phase, 22, "white", bold=True)
        text(W - 22, 590, "白圈为区域中心，虚线为停点投影", 17, ref.MUTED, "rm")
        metrics = [
            ("停点偏距", f"{r['post']['offset'] * 100:.1f} cm"),
            ("停点高度", f"{r['post']['stop'][2] * 100:.1f} cm"),
            ("下一抓路程", f"{q['approach'] * 100:.1f} cm"),
            ("下一抓至试提", f"{q['timing']['pick'] * 0.001:.2f} s"),
        ]
        for j, (key, val) in enumerate(metrics):
            text(24 + 173 * j, 647, key)
            text(24 + 173 * j, 694, val, 28, color, bold=True)
    return im


def render(preview=False):
    b.d.b.init("holdout")
    tasks = b.pairs(600, 780125, 342000000)
    w = np.load(b.OUT / "r24.npz")["w"]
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
        str(b.OUT / "r24.mp4"),
    ]
    enc = None if preview else subprocess.Popen(args, stdin=subprocess.PIPE)
    try:
        for i in examples():
            pair = [capture(tasks[i], mat) for mat in (b.BASE, w)]
            m = pair[0][0][0].t.m
            m.vis.global_.offwidth, m.vis.global_.offheight = W, H
            m.vis.quality.offsamples = 2
            end = max(
                clips[0].stamp[-1] + q["timing"]["pick"] * 0.001 for clips, r, q in pair
            )
            print(i, end, flush=True)
            with mj.Renderer(m, height=H, width=W) as renderer:
                if preview:
                    draw(renderer, pair, pair[0][0][0].stamp[-1]).save(
                        b.OUT / f"stop{i}.png"
                    )
                    continue
                for t in np.arange(-0.44, end + 0.23, 1 / FPS):
                    enc.stdin.write(draw(renderer, pair, t).tobytes())
    finally:
        if enc:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("video encoding failed")


if __name__ == "__main__":
    render("--preview" in sys.argv)
