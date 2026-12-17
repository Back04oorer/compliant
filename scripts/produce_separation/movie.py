"""Contact-timed slow motion, one MuJoCo sample per frame."""

import argparse
import subprocess
from functools import lru_cache

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_side.bench import SHAPE, scene
from scripts.produce_wrist.movie import BG, DIM, FRUIT, GREEN, ORANGE
from scripts.produce_wrist.movie import font as load_font

from .policy import OUT

RED = "#FF6C64"
WHITE = "#F0F7FB"
MUTED = "#29404A"
LO = -82
HI = 114
font = lru_cache(maxsize=6)(load_font)


def axis_plot(pen, x, row, at):
    def pixel(ms):
        return round(x + 36 + (ms - LO) * 642 / (HI - LO))

    y = 600
    t = int(row["release"])
    j = int(row["hit"])
    pen.line((pixel(LO), y, pixel(HI), y), fill=MUTED, width=12)
    for ms in range(LO, HI):
        if row["contacts"][t + ms]:
            color = RED if j >= 0 and t + ms >= j else "#76ABC0"
            pen.rectangle((pixel(ms), y - 6, pixel(ms + 1), y + 6), fill=color)
    for ms in (-60, -30, 0, 30, 60, 90):
        pen.line((pixel(ms), y + 12, pixel(ms), y + 17), fill=DIM)
        pen.text((pixel(ms), y + 33), str(ms), font=font(16), anchor="mm", fill=DIM)
    pen.line((pixel(0), y - 15, pixel(0), y + 12), fill=WHITE, width=1)
    pen.line((pixel(at), y - 18, pixel(at), y + 18), fill=WHITE, width=3)


def render(model, seeds):
    big, small = font(26, True), font(20)
    output = OUT / f"{model}_contact.mp4"
    cmd = [
        ".venv-lift/bin/ffmpeg",
        "-y",
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1444x722",
        "-r",
        "50",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for no, seed in enumerate(seeds):
            with np.load(OUT / f"replay_{model}_{seed}.npz") as f:
                pair = [
                    {k[2:]: f[k] for k in f if k.startswith(f"{i}_")} for i in range(2)
                ]
                shape = int(f["shape"])
            fruit = str(pair[0]["name"])
            t = scene(fruit, SHAPE[fruit][shape])
            t.m.vis.global_.offwidth, t.m.vis.global_.offheight = 760, 520
            t.m.vis.quality.offsamples = 2
            axis = pair[0]["axis"]
            az = np.degrees(np.arctan2(axis[1], axis[0])) + 90
            if np.cos(np.radians(az)) < 0:
                az += 180
            cam = mj.MjvCamera()
            cam.azimuth, cam.distance, cam.elevation = az, 0.51, -18
            with mj.Renderer(t.m, height=448, width=720) as view:
                for now in range(LO, HI):
                    im = Image.new("RGB", (1444, 722), BG)
                    pen = ImageDraw.Draw(im)

                    def label(x, y, text, c=WHITE, style=small, a="lm", p=pen):
                        p.text((x, y), text, anchor=a, font=style, fill=c)

                    for side, r in enumerate(pair):
                        x = 724 * side
                        i = int(r["release"]) + now
                        hit = int(r["hit"])
                        lag = hit - int(r["release"])
                        cam.lookat[:] = r["pivot"]
                        t.d.qpos[:] = r["q"][i]
                        mj.mj_forward(t.m, t.d)
                        view.update_scene(t.d, cam)
                        im.paste(Image.fromarray(view.render()), (x, 62))
                        label(
                            x + 24,
                            31,
                            ("r16d", model)[side],
                            (ORANGE, GREEN)[side],
                            big,
                        )
                        label(x + 169, 31, f"{FRUIT[fruit]}    /    重抓后抛出")
                        label(
                            x + 693,
                            31,
                            f"开度    {1000 * r['width'][i]:.1f} mm",
                            WHITE,
                            small,
                            "rm",
                        )
                        if now < 0:
                            label(x + 28, 548, "离手前", DIM, big)
                        elif hit >= 0 and now >= lag:
                            label(x + 28, 548, f"再次触指    +{lag} ms", RED, big)
                            if r["contacts"][i]:
                                pen.rectangle(
                                    (x + 2, 64, x + 717, 507), outline=RED, width=5
                                )
                        else:
                            label(x + 28, 548, "已离手", GREEN, big)
                        label(x + 691, 548, f"{now:+d} ms", WHITE, big, "rm")
                        axis_plot(pen, x, r, now)
                    pen.line((20, 660, 1424, 660), fill=MUTED)
                    label(
                        22,
                        692,
                        f"{no + 1:02d}    /    MuJoCo     0.05×     ·     每帧 1 ms",
                        DIM,
                    )
                    label(722, 692, "0 ms  对齐各自离手时刻", WHITE, small, "mm")
                    label(1410, 692, "红色标出再次触指的时间", RED, small, "rm")
                    enc.stdin.write(im.tobytes())
    if enc.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("seeds", type=int, nargs="+")
    render(**vars(p.parse_args()))
