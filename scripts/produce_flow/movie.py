"""Native MuJoCo playback with a rolling 2.5 s trace of the actual tip speed."""

import argparse
import json
import subprocess

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_smooth.policy import CENTER, HALF
from scripts.produce_wrist.bounds import area
from scripts.produce_wrist.movie import (
    BG,
    DIM,
    FRUIT,
    GREEN,
    STAGE,
    ProbeSession,
    RefeedBench,
    calibration,
    dot,
    font,
)

from .policy import OUT


def render(first, last):
    src = OUT / "r13_free_noisy"
    rows = json.loads(src.with_suffix(".json").read_text())
    assert 1 <= first <= last <= len(rows)
    assert len({x["scene"] for x in rows[first - 1 : last]}) == 1
    with np.load(src.with_suffix(".npz")) as file:
        data = dict(file)
    tick = np.flatnonzero((data["idx"] >= first) & (data["idx"] <= last))
    np.testing.assert_allclose(np.diff(data["stamps"][tick]), 0.01, atol=1e-7)
    bench = RefeedBench(ProbeSession().actor.limits)
    bench.setup({})
    t = bench.table
    t.m.vis.global_.offwidth = 1440
    t.m.vis.global_.offheight = 540
    t.m.vis.quality.offsamples = 2
    camera = mj.MjvCamera()
    camera.lookat[:] = [-0.38, -0.325, 0.165]
    camera.azimuth, camera.distance, camera.elevation = 173, 1.245, -20
    _, K, T, _ = calibration()
    outline = area(K, T, CENTER, HALF)
    tray = [k for k, n in enumerate(t.names) if n.startswith("tray_")]
    alpha = t.m.geom_rgba[tray, 3].copy()
    pts = []
    for i in tick:
        t.d.qpos[:] = data["poses"][i]
        mj.mj_forward(t.m, t.d)
        pts.append(t.d.site_xpos[t.tip].copy())
    speed = np.zeros(len(tick))
    speed[4:] = np.linalg.norm(np.subtract(pts[4:], pts[:-4]), axis=1) / 0.04
    big, small = font(25, True), font(20)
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
        "1444x684",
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
        str(OUT / "r13.mp4"),
    ]
    with (
        mj.Renderer(t.m, height=480, width=800) as wide,
        mj.Renderer(t.m, height=480, width=640) as top,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as process,
    ):
        for i in tick[::4]:
            j = i - tick[0]
            idx = data["idx"][i]
            row = rows[idx - 1]
            phase = data["phases"][i]
            t.d.qpos[:] = data["poses"][i]
            mj.mj_forward(t.m, t.d)
            t.m.geom_rgba[tray, 3] = 0
            wide.update_scene(t.d, camera)
            t.m.geom_rgba[tray, 3] = alpha
            if phase in ("swing", "follow"):
                off = t.m.joint(row["fruit"] + "_free").qposadr[0]
                for k in range(max(i - 36, tick[0]), i, 3):
                    p = data["poses"][k, off : off + 3]
                    if data["idx"][k] == idx and p[2] > 0.055:
                        dot(wide.scene, p, 0.0014 + 0.0001 * (36 + k - i))
            top.update_scene(t.d, "grasp_top")
            view = top.render()
            cv2.polylines(view, [outline], True, (47, 240, 199), 2, cv2.LINE_AA)
            frame = Image.new("RGB", (1444, 684), BG)
            frame.paste(Image.fromarray(wide.render()), (0, 62))
            frame.paste(Image.fromarray(view), (804, 62))
            pen = ImageDraw.Draw(frame)

            def label(x, y, s, color="white", style=big, anchor="lm", pen=pen):
                pen.text((x, y), s, fill=color, font=style, anchor=anchor)

            label(22, 30, "r13    /    连续抓抛      ·      PPO  100 Hz")
            label(778, 30, "MuJoCo     1×", DIM, small, "rm")
            label(826, 30, "FoundationPose")
            label(1420, 30, "合成 RGB-D     /     30 × 30 cm", DIM, small, "rm")
            fruit = FRUIT[row["fruit"]] if phase != "wait" else "等待补料"
            label(
                22, 578, f"{idx - first + 1:02d} / {last - first + 1:02d}     {fruit}"
            )
            stage = STAGE[phase]
            if phase == "follow":
                stage = (
                    f"飞行 {100 * row['distance']:.0f} cm"
                    if row.get("success")
                    else "未完成"
                )
            label(22, 638, stage, GREEN)
            label(273, 578, "夹爪速度     ·     最近 2.5 秒", DIM, small)
            label(273, 638, f"{speed[j]:.2f} m/s")
            pen.line([(470, 656), (1000, 656)], fill=DIM)
            curve = [
                (1000 - (j - k) * 2.12, 656 - 37 * speed[k])
                for k in range(max(0, j - 250), j + 1)
            ]
            if len(curve) > 1:
                pen.line(curve, fill=GREEN, width=3, joint="curve")
            pen.ellipse((995, curve[-1][1] - 5, 1005, curve[-1][1] + 5), fill="white")
            label(1420, 578, data["ids"][i] or "等待观测", DIM, small, "rm")
            label(1420, 638, f"{j / 100:05.2f} s", "white", big, "rm")
            pen.rectangle([0, 679, int(1444 * (j + 1) / len(tick)), 683], fill=GREEN)
            process.stdin.write(frame.tobytes())
    if process.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("first", type=int)
    cli.add_argument("last", type=int)
    render(**vars(cli.parse_args()))
