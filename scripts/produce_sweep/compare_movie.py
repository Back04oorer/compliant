"""Compare synchronized carrot and banana swings from two independent FP runs."""

import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_flow.policy import OUT as PREV
from scripts.produce_wrist.movie import (
    BG,
    DIM,
    FRUIT,
    GREEN,
    ORANGE,
    STAGE,
    ProbeSession,
    RefeedBench,
    font,
)

from .movie import read
from .policy import OUT


def paired(n, t):
    a, b = read("r13", n, n, PREV), read("r14c", n, n)
    u, v = a[1], b[1]
    np.testing.assert_array_equal(u["phases"], v["phases"])
    start = np.flatnonzero(u["phases"] == "approach")[0]
    np.testing.assert_allclose(u["poses"][start], v["poses"][start], rtol=0, atol=1e-8)
    for key in ("seed", "fruit", "xy", "yaw", "xy_error_mm"):
        assert a[0][n - 1][key] == b[0][n - 1][key]
    # Match the actual pose exactly. Separate RGB-D runs differ in the
    # detected banana angle by 0.00064 degrees.
    assert abs(a[0][n - 1]["observed_yaw"] - b[0][n - 1]["observed_yaw"]) < 0.001
    speeds = []
    for data in (u, v):
        tips = []
        for q in data["poses"]:
            t.d.qpos[:] = q
            mj.mj_forward(t.m, t.d)
            tips.append(t.d.site_xpos[t.tip].copy())
        speeds.append(np.linalg.norm(np.subtract(tips[4:], tips[:-4]), axis=1) / 0.04)
    return FRUIT[a[0][n - 1]["fruit"]], u, v, np.array(speeds)


def render():
    bench = RefeedBench(ProbeSession().actor.limits)
    bench.setup({})
    t = bench.table
    t.m.vis.global_.offwidth, t.m.vis.global_.offheight = 760, 520
    t.m.vis.quality.offsamples = 2
    for k, name in enumerate(t.names):
        if name.startswith("tray_"):
            t.m.geom_rgba[k, 3] = 0
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.42, -0.27, 0.19]
    cam.azimuth, cam.distance, cam.elevation = 149, 1.16, -16
    bold, small = font(28, True), font(20)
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
        "1444x740",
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
        "17",
        "-movflags",
        "+faststart",
        str(OUT / "comparison.mp4"),
    ]
    with (
        mj.Renderer(t.m, height=460, width=720) as view,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for n in (1, 8):
            name, u, v, speeds = paired(n, t)
            phases = u["phases"]
            a = np.flatnonzero(phases == "approach")[0]
            b = np.flatnonzero(phases == "probe")[0]
            end = len(phases) - 3
            x = np.linspace(245, 1405, end - a)
            for step, start, rate in [
                (4, a, "原速  1×"),
                (1, b - 15, "起提慢放  0.25×"),
            ]:
                for j in range(start, end, step):
                    im = Image.new("RGB", (1444, 740), BG)
                    pen = ImageDraw.Draw(im)
                    for i, (data, model, color) in enumerate(
                        [(u, "r13", ORANGE), (v, "r14c", GREEN)]
                    ):
                        t.d.qpos[:] = data["poses"][j]
                        mj.mj_forward(t.m, t.d)
                        view.update_scene(t.d, cam)
                        im.paste(Image.fromarray(view.render()), (724 * i, 62))
                        pen.text(
                            (24 + i * 724, 31),
                            model,
                            font=bold,
                            fill=color,
                            anchor="lm",
                        )
                        pen.text(
                            (696 + i * 724, 31),
                            name + "    /    " + STAGE[phases[j]],
                            font=small,
                            fill="white",
                            anchor="rm",
                        )
                    pen.text((22, 558), rate, font=bold, fill="white", anchor="lm")
                    pen.text(
                        (245, 558),
                        "夹爪速度   m/s     ·     同起姿与来料",
                        font=small,
                        fill=DIM,
                        anchor="lm",
                    )
                    pen.text(
                        (1405, 558),
                        f"MuJoCo     /     第 {n} 件      +{(j - a) / 100:.2f} s",
                        font=small,
                        fill=DIM,
                        anchor="rm",
                    )
                    for h in range(3):
                        y = 709 - 48 * h
                        pen.line((245, y, 1405, y), fill="#26444d")
                        pen.text((232, y), str(h), font=small, fill=DIM, anchor="rm")
                    for i, (model, color) in enumerate(
                        [("r13", ORANGE), ("r14c", GREEN)]
                    ):
                        pen.text(
                            (22, 624 + 54 * i),
                            f"{model}    {speeds[i, j - 2]:.2f}",
                            font=bold,
                            fill=color,
                            anchor="lm",
                        )
                        curve = list(zip(x, 709 - 48 * speeds[i, a - 2 : end - 2]))
                        pen.line(curve, fill=color, width=3, joint="curve")
                    pen.line((x[j - a], 590, x[j - a], 715), fill="white", width=2)
                    enc.stdin.write(im.tobytes())
    if enc.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    render()
