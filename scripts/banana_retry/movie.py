"""Render the recorded arm with simulated fruit and a separately simulated candidate."""

import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .recording import OUT, model, record, replay
from .rollout import Experiment


def sequences():
    left, right = [], []
    t = model()
    replay(
        t,
        record(),
        capture=lambda obj, row: left.append((row[0], obj.d.qpos.copy(), row[2])),
    )
    sim = Experiment()
    with np.load(OUT / "selected.npz") as f:
        x = f["residual_mm"]

    def collect(t, i, phase, z, held):
        right.append([phase, t.d.qpos.copy(), len(held)])

    sim.trial(x, video=collect)
    k = next(i for i, r in enumerate(right) if r[0] == "swing")
    return t, left, [(0.01 * (i - k), q, n) for i, (_, q, n) in enumerate(right)]


def camera(close):
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.39, -0.043, 0.055] if close else [-0.34, -0.23, 0.265]
    cam.distance, cam.azimuth, cam.elevation = (
        (0.345, 26, -15) if close else (1.18, 3, -15)
    )
    return cam


def font(sz, bold=False):
    face = "Bold" if bold else "Regular"
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + face + ".ttc", sz, index=2
    )


def main():
    t, left, right = sequences()
    f1, f2, f3 = font(24, True), font(19), font(15)
    cols = ["#ffd5a0", "#7ce2ce"]
    cmd = [
        ".venv-lift/bin/ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x640",
        "-r",
        "30",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(OUT / "banana-replay.mp4"),
    ]
    with (
        mj.Renderer(t.m, 480, 640) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as movie,
    ):
        for close in (True, False):
            cam = camera(close)
            times = (
                np.linspace(-0.295, 0.255, 154)
                if close
                else np.linspace(-0.63, 1.53, 141)
            )
            for j, stamp in enumerate(times):
                out = Image.new("RGB", (1280, 640), "#111c28")
                pen = ImageDraw.Draw(out)
                for side, seq in enumerate((left, right)):
                    _, q, contacts = min(seq, key=lambda r: abs(r[0] - stamp))
                    t.d.qpos[:] = q
                    mj.mj_forward(t.m, t.d)
                    renderer.update_scene(t.d, camera=cam)
                    out.paste(Image.fromarray(renderer.render()), (side * 640, 77))
                    x = side * 640 + 24
                    pen.text(
                        (x, 7),
                        [
                            "原策略   /   真机关节与开度记录",
                            "调整后   /   PPO 闭环仿真",
                        ][side],
                        font=f1,
                        fill=cols[side],
                    )
                    pen.text(
                        (x, 45),
                        [
                            "香蕉运动由模型推算，非现场录像",
                            "同一锁定位置，未在真机验证",
                        ][side],
                        font=f2,
                        fill="#c1cbd4",
                    )
                    w = -1000 * np.diff(q[t.fingers]).item()
                    if close:
                        label = f"夹爪开度  {w:4.1f} mm     接触香蕉的手指  {int(contacts)} / 2"
                    else:
                        label = [
                            "实测臂轨迹重放结束，画面停留"
                            if stamp > left[-1][0]
                            else "实测臂轨迹重放",
                            "模拟落盘" if stamp > 1.08 else "完整抓抛过程",
                        ][side]
                    pen.text((x, 565), label, font=f2, fill=cols[side])
                pen.line((640, 0, 640, 600), fill="#364858", width=2)
                pen.text(
                    (24, 607),
                    ("慢放  ×0.11" if close else "慢放  ×0.46")
                    + "      |      以开始上抛为零点      "
                    + f"{stamp:+.2f} s"
                    + "      |      两侧均为 MuJoCo 重建，接触状态为模拟值",
                    font=f3,
                    fill="#b2bdca",
                )
                if j in (79, 105):
                    out.save(OUT / f"check-{close}-{j}.jpg")
                for _ in range(
                    24
                    if (j == len(times) - 1 or (close and abs(stamp) < 0.0018))
                    else 1
                ):
                    movie.stdin.write(out.tobytes())
        movie.stdin.close()
        if movie.wait():
            raise RuntimeError("encoding failed")


if __name__ == "__main__":
    main()
