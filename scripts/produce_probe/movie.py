"""Matched banana trials with and without an imposed slip, rendered from MuJoCo."""

import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_arc65.movie import BG, DIM, font

from . import evaluate as ev


def record(mode):
    seed = 18300000
    ev.env.starts[seed % len(ev.env.starts)] = ev.record
    rows = []

    def capture(t, phase, r, a):
        label = {
            "probe": "闭爪试提",
            "close": "夹取",
            "reopen": "张爪",
            "observe": "等待新位姿",
            "swing": "抛出" if r["release"] else "继续起摆",
            "hold": "随挥完成",
            "transfer": "再次抓取" if a.fresh else "接近",
            "approach": "抬离",
            "settle": "停稳",
            "descend": "下降",
        }[phase]
        rows.append(
            (
                t.d.time,
                t.d.qpos.copy(),
                label,
                len(a.fresh) + 1,
                a.aperture * 1000,
                phase,
            )
        )

    _, r = ev.train.episode(
        dict(np.load(ev.u.OUT / "policy.npz")),
        seed,
        mode,
        0.0,
        False,
        ev.pose,
        capture=capture,
    )
    assert r["good"] and len(r["fresh"]) == int(mode == "slip")
    print(mode, r["commands"], r["distance"], flush=True)
    return rows


def main():
    ev.init()
    scenes = [record(mode) for mode in ("normal", "slip")]
    t = next(iter(ev.env.b.models.values()))
    t.m.vis.global_.offwidth = 1120
    t.m.vis.global_.offheight = 410
    t.m.vis.quality.offsamples = 2
    wide, detail = mj.MjvCamera(), mj.MjvCamera()
    wide.lookat[:] = [-0.38, -0.325, 0.21]
    wide.azimuth, wide.distance, wide.elevation = 171, 1.30, -16
    detail.lookat[:] = [-0.409, -0.07, 0.071]
    detail.azimuth, detail.distance, detail.elevation = 6, 0.39, -26
    title, small = font(22, True), font(19)
    path = ev.u.OUT / "banana.mp4"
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
        "1120x510",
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
        str(path),
    ]
    with (
        mj.Renderer(t.m, height=410, width=702) as w,
        mj.Renderer(t.m, height=410, width=414) as d,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for label, rows in zip(["01   正常夹持", "02   首次试提时模拟打滑"], scenes):
            times = np.array([r[0] for r in rows])
            clock = times[0]
            while clock < times[-1] + 0.45:
                i = max(0, int(np.searchsorted(times, clock, side="right")) - 1)
                stamp, q, phase, n, gap, stage = rows[i]
                slow = stage == "probe" or any(
                    r[-1] == "probe" for r in rows[max(0, i - 12) : i]
                )
                rate = 0.25 if slow else 1.0
                t.d.qpos[:] = q
                mj.mj_forward(t.m, t.d)
                frame = Image.new("RGB", (1120, 510), BG)
                for x, renderer, camera in [(0, w, wide), (706, d, detail)]:
                    renderer.update_scene(t.d, camera)
                    frame.paste(Image.fromarray(renderer.render()), (x, 50))
                draw = ImageDraw.Draw(frame)
                draw.text(
                    (20, 24),
                    "r10   /   " + label,
                    anchor="lm",
                    font=title,
                    fill="white",
                )
                draw.text(
                    (682, 24),
                    f"MuJoCo 仿真    {rate:g}×",
                    anchor="rm",
                    font=small,
                    fill=DIM,
                )
                draw.text((722, 24), "香蕉近景", anchor="lm", font=title, fill="white")
                draw.text(
                    (1100, 24), f"爪距  {gap:.1f} mm", anchor="rm", font=small, fill=DIM
                )
                draw.text(
                    (20, 484),
                    f"第 {n} 次抓取    /    {phase}",
                    anchor="lm",
                    font=title,
                    fill="#89f1d9",
                )
                draw.text(
                    (682, 484),
                    f"{stamp - times[0]:.2f} s",
                    anchor="rm",
                    font=small,
                    fill=DIM,
                )
                draw.text(
                    (722, 484),
                    f"PPO    ·    已重定位 {n - 1} 次",
                    anchor="lm",
                    font=small,
                    fill="white",
                )
                enc.stdin.write(frame.tobytes())
                clock += 0.04 * rate
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("encoder failed")


if __name__ == "__main__":
    main()
