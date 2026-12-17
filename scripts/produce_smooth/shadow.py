"""Fixed-input motor shadow. Phase boundaries and sensors are from r11a."""

import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.produce_wrist.audit_r11a import PINS, Shadow, trials
from sim.piper_fast_grasp.produce_direct import Direct
from sim.piper_fast_grasp.produce_once import Lock, Track
from sim.piper_fast_grasp.produce_recovery import Policy
from sim.piper_fast_grasp.produce_recovery_real import LiveSession

from .bench import BAGS, r10
from .policy import OUT, Network, Smooth


class FixedPhase(Smooth, Shadow):
    # Compare the same policy calls at exactly the recorded positions. Neither
    # replay may decide when to switch in this specific diagnostic.
    def reach_commands(self, name, phase):
        for i in range(self.reach_length):
            label = "approach" if i >= 45 else phase
            q, g = Direct.act(self, name, label, i % 45, self.high, self.angle)
            yield label, q, min(g, self.preopen[name])


def predict(a, loop, weights, rows, length, coef):
    r = rows[0]
    a.coef = coef
    a.configure(loop.edge, Policy(weights), loop.vision)
    a.resume = r["q_in"] if r["phase"] == "transfer" else None
    a.reach_length = length
    a.previous_stamp = -np.inf
    track = Track(r["uid"], np.array(r["pose"]), r["pose_time"], 3)
    a.begin(Lock(r["fruit"], track, r["mesh_dz"]), [*r["q_in"], r["width_in"]])
    y = []
    prev = None
    for r in rows:
        a.sample_stamp = r["joint_sample"]
        a.effort = r["grip_effort"]
        v = np.array(r["qd_in"])
        velocity = v if prev is None else a.velocity_input(v, prev)
        prev = v
        x = SimpleNamespace(q=r["q_in"], qd=velocity, width=r["width_in"])
        phase, target, _ = a.next_target(x)
        assert phase == r["phase"]
        y.append(target[:7])
    return np.degrees(y)


def chart(old, new, t):
    im = Image.new("RGB", (1080, 500), "#f8fafc")
    d = ImageDraw.Draw(im)
    ink, orange, green = "#182d45", "#b94b22", "#02766f"

    def label(x, y, text, size=18, color=ink, anchor="la"):
        font = ImageFont.truetype(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2
        )
        d.text((x, y), text, font=font, fill=color, anchor=anchor)

    label(46, 16, "J7 目标角  /  柠檬 13  ·  同一段真机反馈离线回放", 29)
    label(45, 66, "●  r11a 原指令", 21, orange)
    label(297, 66, "●  r12 离线输出", 21, green)
    label(1011, 66, "沿用原切换时刻，非实测运动", 17, anchor="ra")

    def xy(ms, y):
        return 475 + ms * 3.58, 410 - (y - 45) * 7.1

    for angle in range(45, 86, 5):
        _, y = xy(0, angle)
        d.line((78, y, 1017, y), fill="#d5dde7")
        label(67, y, str(angle) + "°", 16, anchor="rm")
    d.line((475, 112, 475, 410), fill="#70819a", width=2)
    label(490, 101, "开始下探", 16)
    for dt in range(-100, 151, 50):
        x, _ = xy(dt, 0)
        label(x, 425, str(dt), 16, anchor="ma")
    label(1014, 455, "相对下探首帧的时间（毫秒）", 16, anchor="ra")
    for v, c in [(old, orange), (new, green)]:
        points = [xy(1000 * t[i], a) for i, a in enumerate(v) if -0.11 < t[i] < 0.15]
        d.line(points, fill=c, width=3)
        for x, y in points:
            d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=c)
    im.save(OUT / "wrist.png")


def main(path):
    a = FixedPhase.trained()
    loop = LiveSession()
    a.trim = loop.actor.trim
    a.select = Network(path)
    weights = dict(np.load(r10.u.OUT / "policy.npz"))
    coef = np.load(path)["coef"]
    out = []
    for name in PINS:
        for rows, _ in trials(BAGS, name):
            stop = next(
                (i for i, r in enumerate(rows) if r["phase"] == "close"), len(rows)
            )
            rows = rows[:stop]
            j = next((i for i, r in enumerate(rows) if r["phase"] == "descend"), None)
            old = np.degrees([r["target"][:7] for r in rows])
            reference = predict(a, loop, weights, rows, j or len(rows), None)
            np.testing.assert_allclose(reference, old, atol=0.001, rtol=0)
            new = predict(a, loop, weights, rows, j or len(rows), coef)
            uid = rows[0]["uid"]
            data = {"uid": uid, "steps": len(rows)}
            for tag, series in [("old", old), ("new", new)]:
                data[tag] = {
                    "j7": series[j - 1 : j + 2, 6].tolist() if j else None,
                    "transition": abs(series[j, 6] - series[j - 1, 6]) if j else None,
                    "step_rms": float(np.mean(np.diff(series, axis=0) ** 2) ** 0.5),
                    "rough_rms": float(
                        np.mean(np.diff(series, n=2, axis=0) ** 2) ** 0.5
                    ),
                }
            if uid == "lemon-13":
                chart(
                    old[:, 6],
                    new[:, 6],
                    np.array([r["monotonic"] for r in rows]) - rows[j]["monotonic"],
                )
            out.append(data)
    for k in ["transition", "step_rms", "rough_rms"]:
        print(
            k,
            [
                float(np.mean([r[tag][k] for r in out if r[tag][k] is not None]))
                for tag in ("old", "new")
            ],
        )
    (OUT / "shadow.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(OUT / ((sys.argv[1] if len(sys.argv) > 1 else "r12") + ".npz"))
