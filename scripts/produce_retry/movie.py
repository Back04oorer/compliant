"""Synchronized 50 fps replay of MuJoCo measurements. No trajectory interpolation."""

import argparse
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_side.bench import SHAPE, scene
from scripts.produce_wrist.movie import BG, DIM, FRUIT, GREEN, ORANGE, STAGE, font

from .policy import OUT


def render(model, items, natural=False):
    big, small = font(26, True), font(20)
    tag = f"{model}_natural" if natural else model
    labels = "r15c", model
    colors = ORANGE, GREEN
    cmd = [
        ".venv-lift/bin/ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1444x720",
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
        str(OUT / f"{tag}_retry.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for index, n in enumerate(items):
            with np.load(OUT / f"pair_{tag}_{n}.npz") as f:
                pair = [
                    {k[2:]: f[k] for k in f if k.startswith(f"{i}_")} for i in range(2)
                ]
                shape = int(f["shape"])
            a = pair[0]
            k = a["open"][0]
            fruit = str(a["name"])
            t = scene(fruit, SHAPE[fruit][shape])
            t.m.vis.global_.offwidth, t.m.vis.global_.offheight = 760, 520
            t.m.vis.quality.offsamples = 2
            cam = mj.MjvCamera()
            cam.azimuth, cam.distance, cam.elevation = 150, 0.84, -20
            cam.lookat[:] = [*a["tip"][k, :2], 0.138]
            cam.lookat[1] -= 0.045
            start = max(0, a["t"][k] - 0.46)
            end = max(r["t"][-1] for r in pair)
            for r in pair:
                r["finish"] = np.flatnonzero(r["phase"] == "swing")[0]
            chart_end = max(r["t"][r["finish"]] for r in pair)

            def across(t, start=start, stop=chart_end):
                return 195 + 1213 * (t - start) / (stop - start)

            base = Image.new("RGB", (1444, 720), BG)
            pen = ImageDraw.Draw(base)
            for level in (0, 10, 20):
                y = 691 - 5 * level
                pen.line((195, y, 1408, y), fill="#29434D")
                pen.text((174, y), str(level), font=small, anchor="rm", fill=DIM)
            for i, r in enumerate(pair):
                pen.text(
                    (23, 612 + 52 * i), labels[i], font=big, anchor="lm", fill=colors[i]
                )
                ss = slice(int(np.searchsorted(r["t"], start)), r["finish"] + 1)
                pen.line(
                    list(zip(across(r["t"][ss]), 691 - 500 * r["tip"][ss, 2])),
                    fill=colors[i],
                    width=3,
                    joint="curve",
                )
            title = FRUIT[fruit] + (
                "   /   连续两次错位" if len(a["open"]) > 1 else "   /   首次错位"
            )
            if natural:
                title = FRUIT[fruit] + f"   /   自然漏抓   #{n}"
            pen.text(
                (22, 547),
                f"{index + 1:02d}    {title}",
                font=big,
                anchor="lm",
                fill="white",
            )
            pen.text(
                (715, 547),
                "重抓期间夹爪中心高度   ·   cm",
                font=small,
                anchor="mm",
                fill=DIM,
            )
            with mj.Renderer(t.m, height=456, width=720) as view:
                for now in np.arange(start, end, 0.02):
                    im = base.copy()
                    pen = ImageDraw.Draw(im)
                    for i, r in enumerate(pair):
                        x = i * 724
                        j = int(np.argmin(abs(r["t"] - now)))
                        phase = str(r["phase"][j])
                        stage = STAGE.get(phase, phase)
                        if phase == "reopen":
                            stage = "张开夹爪"
                        if phase == "transfer" and j >= k:
                            stage = "对准新抓点"
                        if phase == "observe" and i == 1:
                            stage = "张爪中重新观察"
                        if now > r["t"][-1]:
                            stage = "本件结束 · 定格"
                        if phase == "hold":
                            stage = "随挥结束"
                        pen.text(
                            (x + 24, 29),
                            labels[i],
                            font=big,
                            anchor="lm",
                            fill=colors[i],
                        )
                        pen.text(
                            (x + 156, 29), stage, font=small, anchor="lm", fill="white"
                        )
                        pen.text(
                            (x + 694, 29),
                            f"{100 * r['tip'][j, 2]:.1f} cm",
                            font=big,
                            anchor="rm",
                            fill=colors[i],
                        )
                        t.d.qpos[:] = r["q"][j]
                        mj.mj_forward(t.m, t.d)
                        view.update_scene(t.d, cam)
                        im.paste(Image.fromarray(view.render()), (x, 58))
                    pen.text(
                        (1408, 547),
                        f"MuJoCo    /    原速 1×    /    {now - start:.2f} s",
                        font=small,
                        anchor="rm",
                        fill=DIM,
                    )
                    u = across(min(now, chart_end))
                    pen.line((u, 581, u, 699), fill="white", width=2)
                    proc.stdin.write(im.tobytes())
    if proc.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--natural", action="store_true")
    parser.add_argument("items", type=int, nargs="+")
    render(**vars(parser.parse_args()))
