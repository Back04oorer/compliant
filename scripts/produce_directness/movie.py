"""Side-by-side replay. Each frame samples a recorded MuJoCo state."""

import itertools
import subprocess
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_arc65.movie import font
from scripts.produce_efficiency.policy import EXTRA
from scripts.produce_side.bench import SHAPE, scene
from scripts.produce_sweep import movie as sweep

from . import audit, bench
from .policy import OUT


def capture(model):
    start, h = audit.carrot()
    bench.init()
    base = bench.base.b.prior.legacy
    base.starts[13] = start
    audit.clocks.heights[0] = h
    task = bench.base.b.prepare([(42000001, start[4], 13, 0.0, True, 0.0, "normal")])[0]
    original = base.r10.env.b.run
    clips = []
    for tag, w in [("r18", None), (model, np.load(OUT / f"{model}.npz")["directness"])]:
        frames = []

        def record(*args, frames=frames, **kwargs):
            hook = kwargs["capture"]

            def observe(state, phase, entry):
                hook(state, phase, entry)
                frames.append(
                    (
                        state.d.time,
                        state.d.qpos.copy(),
                        phase,
                        state.d.site_xpos[state.tip].copy(),
                    )
                )

            return original(*args, **dict(kwargs, capture=observe))

        with patch.object(base.r10.env.b, "run", record):
            row = bench.run((task, w, None))
        assert row["ok"]
        t, q, tags, x = map(np.array, zip(*frames))
        t -= t[0]
        j = np.flatnonzero(tags == "probe")[0]
        k = np.flatnonzero(tags == "swing")[-1]
        tags = tags.astype("U16")
        tags[k - EXTRA + 1 : k + 1] = "return"
        print(tag, row["path"], row["pick"], t[-1])
        clips.append((t, q, tags, x, j, row))
    return clips


def trace(view, points, color):
    for a, b in itertools.pairwise(points):
        if np.linalg.norm(a - b) < 0.0001:
            continue
        g = view.geoms[view.ngeom]
        geom = mj.mjtGeom.mjGEOM_CAPSULE
        mj.mjv_initGeom(g, geom, np.zeros(3), np.zeros(3), np.eye(3).flatten(), color)
        mj.mjv_connector(g, geom, 0.0016, a, b)
        view.ngeom += 1


def render(model):
    clips = capture(model)
    obj = scene("carrot", SHAPE["carrot"][0])
    obj.m.vis.global_.offwidth = 760
    obj.m.vis.global_.offheight = 532
    obj.m.vis.quality.offsamples = 4
    cam = mj.MjvCamera()
    cmd = [
        ".venv-lift/bin/ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1448x704",
        "-r",
        "40",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "3",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(OUT / "compare.mp4"),
    ]
    large, small = font(25, True), font(19)
    colors = ["#FFBE78", "#62E8D2"]
    with (
        mj.Renderer(obj.m, height=508, width=720) as render,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for close in (True, False):
            if close:
                cam.lookat[:] = [-0.374, -0.101, 0.102]
                cam.azimuth, cam.distance, cam.elevation = 48, 0.49, -15
                duration = max(c[0][c[4]] for c in clips) * 4 + 0.6
            else:
                cam.lookat[:] = [-0.31, -0.295, 0.245]
                cam.azimuth, cam.distance, cam.elevation = 16, 1.12, -20
                duration = max(c[0][-1] for c in clips) + 0.4
            for i in range(round(40 * duration)):
                stamp = i / (160 if close else 40)
                img = Image.new("RGB", (1448, 704), "#0B1B25")
                pen = ImageDraw.Draw(img)
                for side, (t, q, tags, x, probe, row) in enumerate(clips):
                    left = side * 728
                    ix = min(
                        probe if close else len(t) - 1,
                        max(0, np.searchsorted(t, stamp, "right") - 1),
                    )
                    obj.d.qpos[:] = q[ix]
                    mj.mj_forward(obj.m, obj.d)
                    render.update_scene(obj.d, cam)
                    if close:
                        trace(
                            render.scene,
                            x[: ix + 1],
                            np.array(
                                [1.0, 0.64, 0.28, 1.0]
                                if not side
                                else [0.1, 1.0, 0.79, 1.0]
                            ),
                        )
                    img.paste(Image.fromarray(render.render()), (left, 68))
                    if close:
                        # The wrist can obscure the trace in the main view.
                        pen.rounded_rectangle(
                            (left + 524, 316, left + 704, 560), 14, "#103041"
                        )
                        pen.text(
                            (left + 614, 340),
                            "末端侧视轨迹",
                            font=small,
                            fill="#D2E3ED",
                            anchor="mm",
                        )
                        plane = (x[:, 1] - x[0, 1] - x[:, 0] + x[0, 0]) / np.sqrt(2)
                        xy = [
                            (left + 673 - 1050 * a, 555 - 1050 * z)
                            for a, z in zip(
                                plane[: ix + 1], x[: ix + 1, 2], strict=True
                            )
                        ]
                        if ix:
                            pen.line(xy, fill=colors[side], width=4)
                        for px, py in [xy[0], xy[-1]]:
                            pen.ellipse(
                                (px - 5, py - 5, px + 5, py + 5), fill=colors[side]
                            )
                    label = "r18" if not side else "r19"
                    pen.text(
                        (left + 22, 34),
                        label + "     /     " + ("接近轨迹" if close else "完整抓抛"),
                        font=large,
                        fill=colors[side],
                        anchor="lm",
                    )
                    pen.text(
                        (left + 698, 34),
                        "MuJoCo     " + ("0.25×" if close else "1×"),
                        font=small,
                        fill="#B9CDDA",
                        anchor="rm",
                    )
                    stage = {**sweep.STAGE, "return": "抛后缓收", "hold": "保持"}[
                        tags[ix]
                    ]
                    pen.text(
                        (left + 22, 612), stage, font=large, fill="white", anchor="lm"
                    )
                    pen.text(
                        (left + 698, 612),
                        f"{t[ix]:.2f} s",
                        font=large,
                        fill="white",
                        anchor="rm",
                    )
                    info = (
                        f"接近行程  {100 * row['path']:.1f} cm       多走  {100 * row['extra']:.1f} cm"
                        if close
                        else f"试提前用时  {row['pick']:.2f} s       抛距  {100 * row['distance']:.1f} cm"
                    )
                    pen.text(
                        (left + 22, 660), info, font=small, fill="#BAD0DE", anchor="lm"
                    )
                    pen.rectangle(
                        (left, 700, left + round(719 * i / (40 * duration)), 703),
                        fill=colors[side],
                    )
                enc.stdin.write(img.tobytes())
    if enc.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    render(sys.argv[1])
