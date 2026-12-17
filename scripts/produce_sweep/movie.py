"""Original speed playback. No IK, interpolation, cuts or reconstruction of actions."""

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


def read(model, first, last, root=OUT):
    src = root / (model + "_free_noisy")
    rows = json.loads(src.with_suffix(".json").read_text())
    if (
        not 1 <= first <= last <= len(rows)
        or len({r["scene"] for r in rows[first - 1 : last]}) != 1
    ):
        raise ValueError("segment includes a scene reset")
    with np.load(src.with_suffix(".npz")) as f:
        idx = np.flatnonzero((f["idx"] >= first) & (f["idx"] <= last))
        data = {k: f[k][idx] for k in f.files}
    np.testing.assert_allclose(np.diff(data["stamps"]), 0.01, atol=1.0e-7)
    return rows, data


def render(model, first, last):
    rows, data = read(model, first, last)
    poses = data["poses"]
    sim = RefeedBench(ProbeSession().actor.limits)
    sim.setup({})
    t = sim.table
    t.m.vis.global_.offwidth = 1400
    t.m.vis.global_.offheight = 540
    t.m.vis.quality.offsamples = 2
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.38, -0.32, 0.18]
    cam.azimuth, cam.distance, cam.elevation = 171, 1.245, -18
    _, K, T, _ = calibration()
    outline = area(K, T, CENTER, HALF)
    tray = [k for k, n in enumerate(t.names) if n.startswith("tray_")]
    alpha = t.m.geom_rgba[tray, 3].copy()
    pts = []
    for q in poses:
        t.d.qpos[:] = q
        mj.mj_forward(t.m, t.d)
        pts.append(t.d.site_xpos[t.tip].copy())
    sp = np.zeros(len(pts))
    sp[4:] = np.linalg.norm(np.subtract(pts[4:], pts[:-4]), axis=1) / 0.04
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
        "1444x688",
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
        str(OUT / (model + ".mp4")),
    ]
    with (
        mj.Renderer(t.m, height=480, width=800) as side,
        mj.Renderer(t.m, height=480, width=640) as top,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for j in range(0, len(poses), 4):
            n = data["idx"][j]
            row = rows[n - 1]
            phase = data["phases"][j]
            t.d.qpos[:] = poses[j]
            mj.mj_forward(t.m, t.d)
            t.m.geom_rgba[tray, 3] = 0
            side.update_scene(t.d, cam)
            t.m.geom_rgba[tray, 3] = alpha
            if phase in ("swing", "follow"):
                off = t.m.joint(row["fruit"] + "_free").qposadr[0]
                for k in range(max(j - 36, 0), j, 3):
                    p = poses[k, off : off + 3]
                    if data["idx"][k] == n and p[2] > 0.055:
                        dot(side.scene, p, 0.0014 + 0.0001 * (36 + k - j))
            top.update_scene(t.d, "grasp_top")
            view = top.render()
            cv2.polylines(view, [outline], True, (47, 240, 199), 2, cv2.LINE_AA)
            frame = Image.new("RGB", (1444, 688), BG)
            frame.paste(Image.fromarray(side.render()), (0, 62))
            frame.paste(Image.fromarray(view), (804, 62))
            pen = ImageDraw.Draw(frame)

            def label(x, y, s, color="white", style=big, anchor="lm", pen=pen):
                pen.text((x, y), s, fill=color, font=style, anchor=anchor)

            label(22, 30, f"{model}    /    连续抓抛      ·      PPO  100 Hz")
            label(778, 30, "MuJoCo     1×", DIM, small, "rm")
            label(826, 30, "FoundationPose")
            label(1420, 30, "合成 RGB-D     /     30 × 30 cm", DIM, small, "rm")
            fruit = FRUIT[row["fruit"]] if phase != "wait" else "等待补料"
            label(22, 578, f"{n - first + 1:02d} / {last - first + 1:02d}     {fruit}")
            stage = STAGE[phase]
            if phase == "follow":
                stage = (
                    f"飞行 {100 * row['distance']:.0f} cm"
                    if row.get("success")
                    else "未完成"
                )
            label(22, 643, stage, GREEN)
            label(273, 578, "夹爪速度     ·     最近 2.5 秒", DIM, small)
            label(273, 640, f"{sp[j]:.2f} m/s")
            pen.line([(470, 660), (1000, 660)], fill=DIM)
            curve = [
                (1000 - (j - k) * 2.12, 660 - 37 * sp[k])
                for k in range(max(0, j - 250), j + 1)
            ]
            if len(curve) > 1:
                pen.line(curve, fill=GREEN, width=3, joint="curve")
            pen.ellipse((995, curve[-1][1] - 5, 1005, curve[-1][1] + 5), fill="white")
            label(1420, 578, data["ids"][j] or "等待观测", DIM, small, "rm")
            width = -np.diff(t.d.qpos[t.fingers]).item()
            label(
                1420,
                640,
                f"开度 {width * 1000:.0f} mm     ·     {j / 100:05.2f} s",
                "white",
                big,
                "rm",
            )
            pen.rectangle([0, 683, int(1444 * (j + 1) / len(poses)), 687], fill=GREEN)
            enc.stdin.write(frame.tobytes())
    if enc.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("first", type=int)
    cli.add_argument("last", type=int)
    render(**vars(cli.parse_args()))
