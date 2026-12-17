"""Inspect commanded closure and measured grip evidence from the three r7 logs."""

import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.produce_speed_real.session import attempts
from sim.piper_fast_grasp.produce_arc65 import LowArc

OUT = Path("outputs/produce_refeed")
LOG = OUT / "r7.jsonl"


def inspect(actor, rows, end):
    def tip(row):
        actor.d.qpos[actor.pos] = row["q_in"]
        mj.mj_forward(actor.m, actor.d)
        return float(actor.d.site_xpos[actor.tip, 2] * 1000)

    desc = [r for r in rows if r["phase"] == "descend"]
    swing = [r for r in rows if r["phase"] == "swing"]
    early = next(
        r for r in desc + rows[rows.index(desc[-1]) + 1 :] if r["jaw_request"] < 0.060
    )
    held = swing[15:26]
    return {
        "session": rows[0]["session"],
        "attempt": rows[0]["attempt"],
        "uid": rows[0]["uid"],
        "name": rows[0]["fruit"],
        "reason": end["reason"],
        "start_close_z_mm": tip(early),
        "start_close_gap_mm": 1000 * early["width_in"],
        "swing_z_mm": tip(swing[0]),
        "swing_width_mm": 1000 * swing[0]["width_in"],
        "carry_width_mm": float(np.median([r["width_in"] * 1000 for r in held])),
        "carry_effort": float(np.median([r["feedback"]["effort"] for r in held])),
        "low_load": bool(
            np.median([abs(r["feedback"]["effort"]) for r in held]) < 0.30
        ),
    }


if __name__ == "__main__":
    actor = LowArc.trained()
    data = [inspect(actor, *a) for a in attempts(LOG)]
    (OUT / "r7_analysis.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2)
    )
    for name in ["banana", "carrot", "lemon"]:
        sample = [r for r in data if r["name"] == name]
        print(name, len(sample), Counter(r["low_load"] for r in sample))
        for low in (False, True):
            print(
                low,
                np.median(
                    [
                        [
                            r[k]
                            for k in [
                                "start_close_z_mm",
                                "swing_z_mm",
                                "carry_width_mm",
                                "carry_effort",
                            ]
                        ]
                        for r in sample
                        if r["low_load"] == low
                    ],
                    axis=0,
                ).round(2),
            )
