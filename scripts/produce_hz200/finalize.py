"""Freeze the checkpoint before evaluating new seeds. No device interface."""

import json

import numpy as np

from .audit import audit
from .compare import compare
from .policy import AXES
from .records import OUT, write


def select():
    regression = json.loads((OUT / "regression.json").read_text())
    clear = [
        k
        for k, rows in regression.items()
        if all(not (r["hard"] or r["bridge_rejects"]) for r in rows)
    ]
    assert clear == ["42_0.6"]
    w = np.load(OUT / "b_epoch_42.npz")["w"]
    np.savez(
        OUT / "selected.npz",
        w=w,
        gain=0.6,
        hz=200,
        reference_hz=100,
        axis_group=AXES,
        predictor=np.load(OUT / "predict.npy"),
        epoch=42,
        base_sha256="5c65f52ed5ba72e2eb351509f51ef6951372eeb2eed06c500a36bfa65c96b576",
    )


def report():
    stats = {g: compare([g], ("100", "split", "selected")) for g in ("fresh", "shift")}
    stats["regression"] = compare(["normal", "blind"], ("100", "split", "selected"))
    write("final", stats)
    for g, rows in stats.items():
        print(g, rows["paired_count"])
        for name in ("100", "split", "selected"):
            r = rows[name]
            print(
                name,
                r["ok"],
                r["hard"],
                r["veto"],
                r["recontact"],
                r["retry_ok"],
                r["retry"],
                *[round(x, 4) for x in r["paired"].values()],
            )


if __name__ == "__main__":
    select()
    audit("fresh", ["selected", "100", "split"])
    for group in ["normal", "blind", "shift"]:
        audit(group, ["selected"])
    report()
