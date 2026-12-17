"""Synchronized 50 fps views of paired physical runs and original-speed FP replay."""

import argparse
import subprocess
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_side.bench import SHAPE, scene
from scripts.produce_sweep import movie as original
from scripts.produce_wrist.movie import BG, DIM, FRUIT, GREEN, ORANGE, STAGE, font

from .policy import OUT


def compare(model, items):
    big, small = font(27, True), font(20)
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
        "1444x738",
        "-r",
        "50",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(OUT / f"{model}_comparison.mp4"),
    ]
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.42, -0.26, 0.197]
    cam.azimuth, cam.distance, cam.elevation = 150, 1.17, -16
    colors = ORANGE, GREEN
    labels = "r14c", model
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for n in items:
            with np.load(OUT / f"pair_{model}_{n}.npz") as f:
                pair = [
                    {k[2:]: f[k] for k in f if k.startswith(f"{i}_")} for i in range(2)
                ]
            fruit = str(pair[0]["name"])
            duration = max(u["t"][-1] for u in pair)
            t = scene(fruit, SHAPE[fruit][0])
            t.m.vis.global_.offwidth, t.m.vis.global_.offheight = 760, 520
            t.m.vis.quality.offsamples = 2
            with mj.Renderer(t.m, height=456, width=720) as view:
                for rate in (1.0, 0.5):
                    for now in np.arange(0, duration, 0.02 * rate):
                        im = Image.new("RGB", (1444, 738), BG)
                        pen = ImageDraw.Draw(im)

                        def label(
                            x, y, text, color="white", style=small, anchor="lm", pen=pen
                        ):
                            pen.text(
                                (x, y), text, font=style, fill=color, anchor=anchor
                            )

                        for i, u in enumerate(pair):
                            j = int(np.argmin(abs(u["t"] - now)))
                            phase = str(u["phase"][j])
                            x = 724 * i
                            t.d.qpos[:] = u["q"][j]
                            mj.mj_forward(t.m, t.d)
                            view.update_scene(t.d, cam)
                            im.paste(Image.fromarray(view.render()), (x, 62))
                            label(x + 22, 31, labels[i], colors[i], big)
                            title = "保持" if phase == "hold" else STAGE[phase]
                            label(x + 132, 31, FRUIT[fruit] + "   /   " + title)
                            label(
                                x + 694,
                                31,
                                "{:.2f} m/s".format(u["speed"][j]),
                                colors[i],
                                big,
                                "rm",
                            )
                        label(
                            24,
                            557,
                            "原速  1×" if rate == 1 else "慢放  0.5×",
                            "white",
                            big,
                        )
                        label(
                            246,
                            557,
                            "夹爪速度    m/s       ·       同起姿与控制时钟",
                            DIM,
                        )
                        label(
                            1406,
                            557,
                            f"MuJoCo      /      实录起姿  {n:02d}      /      {now:.2f} s",
                            DIM,
                            small,
                            "rm",
                        )
                        for h in range(3):
                            y = 705 - 50 * h
                            pen.line((246, y, 1406, y), fill="#26454E")
                            label(225, y, str(h), DIM, small, "rm")
                        for i, u in enumerate(pair):
                            label(28, 625 + 48 * i, labels[i], colors[i], big)
                            pen.line(
                                list(
                                    zip(
                                        246 + 1160 * u["t"] / duration,
                                        705 - 50 * u["speed"],
                                    )
                                ),
                                fill=colors[i],
                                width=3,
                                joint="curve",
                            )
                        v = 246 + 1160 * now / duration
                        pen.line((v, 587, v, 714), fill="white", width=2)
                        enc.stdin.write(im.tobytes())
    if enc.returncode:
        raise RuntimeError("encoding failed")


def refill(model, first, last):
    with (
        patch.object(original, "OUT", OUT),
        patch.object(original, "read", lambda m, a, b: read(m, a, b, root=OUT)),
    ):
        original.render(model, first, last)


read = original.read
if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("--items", type=int, nargs="+")
    cli.add_argument("--feed", type=int, nargs=2)
    args = cli.parse_args()
    if args.items:
        compare(args.model, args.items)
    if args.feed:
        refill(args.model, *args.feed)
