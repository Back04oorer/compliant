"""Compare encoder measurements to the acknowledged command history and to replay."""

import json

import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_arc65.movie import font

from . import identify
from .records import OUT, logs, write


def offsets(trials):
    grid = np.arange(0, 221)
    errors = []
    for a in trials:
        ix = np.searchsorted(a.ack, a.sensor[None, :] - grid[:, None], side="right") - 1
        q = np.column_stack((a.q, a.jaw))
        err = a.u[np.maximum(ix, 0)] - q
        err[:, a.sensor < 230] = 0
        err[:, (abs(a.effort) >= 0.62) | (a.jaw <= 0.031), 7] = 0
        errors.append((err**2).sum(1))
    total = np.sum(errors, 0)
    return {
        "best_shift_ms": grid[total.argmin(0)],
        "rms_ratio": np.sqrt(total.min(0) / total[0]),
        "episode_median": np.median(grid[np.array(errors).argmin(1)], 0),
    }


def chart():
    trials = list(logs())
    write("offsets", {"today": offsets(trials[14:]), "all": offsets(trials)})
    plant = json.loads((OUT / "plant.json").read_text())
    identify.init()
    i = 31
    a = trials[i]
    assert not a.fit
    q0 = identify.simulate((i, 1.0))[np.rint(a.ack).astype(int), 6]
    qc = identify.simulate((i, plant["kd"]))[
        np.maximum(0, np.rint(a.sensor - plant["arm_ms"]).astype(int)), 6
    ]
    q = a.q[:, 6]
    yellow = "#FFBE6F"
    teal = "#41E4CB"
    gray = "#B0BDD3"
    blue = "#6DABFF"
    scale = 2
    im = Image.new("RGB", (1240 * scale, 758 * scale), "#0D1C2B")
    pen = ImageDraw.Draw(im)

    def line(points, color, w=1):
        pen.line(
            [(int(x * scale), int(y * scale)) for x, y in points],
            fill=color,
            width=scale * w,
            joint="curve",
        )

    def text(x, y, s, size=20, color="white", bold=False, anchor="lm"):
        pen.text(
            (scale * x, scale * y),
            s,
            font=font(scale * size, bold),
            fill=color,
            anchor=anchor,
        )

    def legend(x, y, s, color):
        line([(x, y), (x + 37, y)], color, 4)
        text(x + 48, y, s, 19, color)

    text(45, 45, "J7 手腕角度   /   真机指令与反馈", 30, bold=True)
    text(
        1192,
        45,
        "r17d    ·    第 18 段    ·    柠檬    ·    独立验证",
        19,
        gray,
        anchor="rm",
    )
    text(45, 103, "角度  (°)", 19, gray)
    legend(650, 103, "MIT 目标", yellow)
    legend(832, 103, "真机反馈", teal)
    legend(1010, 103, "校准后仿真", blue)

    def panel(top, bottom, ticks, curves):
        def y(v):
            return bottom - (bottom - top) * (v - ticks[0]) / (ticks[-1] - ticks[0])

        def x(v):
            return 100 + v * 0.535

        for j in ticks:
            line([(100, y(j)), (1190, y(j))], "#38566D" if j == 0 else "#203B50")
            text(82, y(j), str(j), 16, gray, anchor="rm")
        for j in range(0, 2001, 250):
            line([(x(j), top), (x(j), bottom)], "#203B50")
            if bottom > 500:
                text(x(j), bottom + 25, str(j), 16, gray, anchor="mm")
        for t, v, color, w in curves:
            line(zip(x(t), y(np.rad2deg(v)), strict=True), color, w)

    panel(
        145,
        398,
        [0, 20, 40, 60, 80, 100],
        [
            (a.ack, a.u[:, 6], yellow, 3),
            (a.sensor, q, teal, 5),
            (a.sensor, qc, blue, 2),
        ],
    )
    text(45, 450, "仿真角度减真机反馈  (°)", 21, bold=True)
    legend(832, 450, "原仿真", yellow)
    legend(1010, 450, "校准后仿真", blue)
    lim = int(np.ceil(np.rad2deg(np.max(abs(np.r_[q0 - q, qc - q]))) / 2) * 2)
    panel(
        490,
        655,
        [-lim, -lim // 2, 0, lim // 2, lim],
        [(a.sensor, q0 - q, yellow, 2), (a.sensor, qc - q, blue, 3)],
    )
    text(
        45,
        724,
        "原仿真按指令回执时刻取值，校准后按关节采样时刻和辨识出的响应偏移取值。",
        17,
        gray,
    )
    text(1192, 724, "时间  (ms)", 18, gray, anchor="rm")
    im.resize((1240, 758), Image.Resampling.LANCZOS).save(OUT / "feedback.png")


if __name__ == "__main__":
    chart()
