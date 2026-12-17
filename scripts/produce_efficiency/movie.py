"""Replay a continuous segment at recorded speed, with end-effector speed."""

from unittest.mock import patch

import numpy as np

from scripts.produce_sweep import movie

from .policy import EXTRA, OUT


def render():
    rows, data = movie.read("continuous_natural", 1, 3, OUT)
    phase = data["phases"].astype("U16")
    for n in np.unique(data["idx"]):
        swing = np.flatnonzero((phase == "swing") & (data["idx"] == n))
        phase[swing[-EXTRA:]] = "return"
    data["phases"] = phase
    with (
        patch.object(movie, "OUT", OUT),
        patch.object(movie, "read", return_value=(rows, data)),
        patch.dict(movie.STAGE, {"return": "抛后缓收"}),
    ):
        movie.render("r18", 1, 3)


if __name__ == "__main__":
    render()
