"""Replay only the two pinned r11a bags. No hardware calls or synthetic feedback."""

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim.piper_fast_grasp.produce_once import Lock, Track
from sim.piper_fast_grasp.produce_probe_session import MeasuredProbe
from sim.piper_fast_grasp.produce_recovery import Policy
from sim.piper_fast_grasp.produce_recovery_real import LiveSession
from sim.piper_fast_grasp.produce_side_limits import SPEED

from .policy import OUT, Wrist
from .runtime import load_network

PINS = {
    "20261216_213320_939a86e3": "035c6f16295435f8d653b70c6a46705484b8a4739c654addd148d5513e1c2306",
    "20261216_213522_8e8a7d63": "2c68d3636f777bc55b220f7ad72269b711fb13afa9f99023ed9993124aac9a39",
}


class Shadow(Wrist, MeasuredProbe):
    pass


def trials(root, name):
    raw = (root / name / f"{name}_0.mcap").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError(name)
    # These files contain one uncompressed std_msgs/String JSON topic.
    rows = []
    for msg in re.findall(rb'\{"[^\x00]+?\}(?=\x00)', raw):
        r = json.loads(msg)
        if r["event"] == "target_accepted":
            assert r["action_id"] == len(rows) + 1
            rows.append(r)
        if r["event"] == "mit_confirmed":
            yield rows, r
            rows = []
    assert not rows


def replay(actor, loop, weights, rows, velocity):
    """Stop the paired comparison as soon as phases diverge."""
    first = rows[0]
    actor.configure(loop.edge, Policy(weights), loop.vision)
    actor.resume = None if first["phase"] == "approach" else first["q_in"]
    actor.previous_stamp = -np.inf
    track = Track(first["uid"], np.array(first["pose"]), first["pose_time"], 3)
    lock = Lock(first["fruit"], track, first["mesh_dz"])
    actor.begin(lock, [*first["q_in"], first["width_in"]])
    commands = []
    alignment = None
    for r in rows:
        if velocity == "qd_in" and r["phase"] not in (
            "approach",
            "transfer",
            "descend",
            "close",
            "probe",
        ):
            break
        actor.effort = r["grip_effort"]
        actor.sample_stamp = r["joint_sample"]
        state = SimpleNamespace(q=r["q_in"], qd=r[velocity], width=r["width_in"])
        command = actor.next_target(state)
        if command is None or command[0] != r["phase"]:
            break
        commands.append(command[1][:7])
        if r["phase"] == "close":
            rot = actor.d.site_xmat[actor.tip].reshape(3, 3)
            yaw = np.arctan2(-rot[1, 0], -rot[0, 0])
            alignment = float(
                np.degrees((yaw - track.xyza()[1] + np.pi / 2) % np.pi - np.pi / 2)
            )
    return np.array(commands), alignment


def chart(rows, out):
    # The plotted timestamps refer to the policy's joint samples and bridge
    # receipts, not the unlogged instants at which the drive applied a command.
    rows = rows[38:65]
    assert rows[0]["uid"] == "lemon-13"
    img = Image.new("RGB", (1080, 515), "#fafbfc")
    d = ImageDraw.Draw(img)

    def label(x, y, text, size=20, color="#273754", anchor="la"):
        path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        d.text(
            (x, y),
            text,
            font=ImageFont.truetype(path, size, index=2),
            fill=color,
            anchor=anchor,
        )

    label(40, 16, "J7 手腕角度  /  柠檬 13  ·  接近转下探", 30)
    label(40, 66, "●  MIT 目标角（回执时间）", 20, "#b54624")
    label(353, 66, "●  关节角（反馈采样时间）", 20, "#14746e")
    label(1014, 66, "单位为度", 18, anchor="ra")
    start = rows[0]["joint_sample"]

    def xy(t, y):
        return 80 + (t - start) * 3400, 433 - (y - 48) * 8.6

    for angle in range(50, 86, 5):
        x, y = xy(start, angle)
        d.line((x, y, 1025, y), fill="#dbe3eb", width=1)
        label(65, y, str(angle), 16, anchor="rm")
    for t in range(0, 276, 50):
        x, _ = xy(start + t / 1000, 0)
        label(x, 452, str(t), 16, anchor="ma")
    label(1025, 452, "毫秒", 17, anchor="ra")
    for field, clock, color in [
        ("target", "monotonic", "#b54624"),
        ("q_in", "joint_sample", "#14746e"),
    ]:
        points = [xy(r[clock], np.degrees(r[field][6])) for r in rows]
        d.line(points, fill=color, width=3)
        for x, y in points:
            d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        if field == "target":
            for i, dx, dy in [(10, 0, -24), (11, 0, 18), (12, 30, -12)]:
                x, y = points[i]
                label(
                    x + dx,
                    y + dy,
                    f"{np.degrees(rows[i][field][6]):.1f}°",
                    18,
                    color,
                    "mm",
                )
    img.save(out)


def audit(root):
    a = Shadow.trained()
    a.select = load_network()
    loop = LiveSession()
    a.trim = loop.actor.trim
    weights = dict(np.load("outputs/produce_probe/policy.npz"))
    result = {}
    for name in PINS:
        cases = []
        matched = []
        ack = []
        for rows, hold in trials(root, name):
            target = np.array([r["target"][:7] for r in rows])
            baseline, err = replay(a, loop, weights, rows, "policy_qd")
            np.testing.assert_allclose(baseline, target, atol=2e-5, rtol=0)
            shadow, _ = replay(a, loop, weights, rows, "qd_in")
            n = len(shadow)
            if n > 1:
                matched.append(np.diff(np.degrees([target[:n], shadow]), axis=1))
            t = np.array([r["monotonic"] for r in rows])
            ack.extend(np.diff(t) * 1000)
            j = next((j for j, r in enumerate(rows) if r["phase"] == "descend"), None)
            peak = np.abs(np.diff(np.degrees(target), axis=0)).max()
            if rows[0]["uid"] == "lemon-13":
                chart(rows, OUT / "j7-lemon13.png")
            cases.append(
                {
                    "uid": rows[0]["uid"],
                    "count": len(rows),
                    "reason": hold["reason"],
                    "ready": sum(bool(r["feedback"]["ready"]) for r in rows),
                    "alignment_deg": err,
                    "matched": n,
                    "hold_delay_ms": (hold["monotonic"] - t[-1]) * 1000,
                    "max_error_rad": float(np.max(abs(baseline - target))),
                    "max_step_deg": float(peak),
                    "speed_fraction": float(
                        np.max(abs(np.array([r["qd_in"] for r in rows])) / SPEED)
                    ),
                    "est_fraction": float(
                        np.max(abs(np.array([r["policy_qd"] for r in rows])) / SPEED)
                    ),
                    "j7_at_descent_deg": np.degrees(target[j - 1 : j + 2, 6]).tolist()
                    if j
                    else None,
                }
            )
        steps = np.concatenate(matched, axis=1)
        result[name] = {
            "trials": cases,
            "ack_ms_p05_p50_p95": np.percentile(ack, [5, 50, 95]).tolist(),
            "matched_steps": steps.shape[1],
            "rms_step_deg_measured_and_shadow": np.sqrt(
                np.mean(steps**2, axis=(1, 2))
            ).tolist(),
        }
    return result


if __name__ == "__main__":
    import sys

    report = audit(Path(sys.argv[1]))
    (OUT / "audit_r11a.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    for k, v in report.items():
        print(
            k,
            sum(t["count"] for t in v["trials"]),
            v["matched_steps"],
            v["rms_step_deg_measured_and_shadow"],
        )
