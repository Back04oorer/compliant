"""Check whether changing the network age or free aperture benefits pickup."""

import numpy as np

from .bench import OUT


def variants():
    for name, source, gain in [
        ("drive", "selected", [1, 1, 1, 1, 0, 0, 0]),
        ("entry", "selected", [0.90, 0.9, 0.9, 0.9, 0, 0, 1.0]),
        ("mixed", "selected", [0.92, 0.92, 0.92, 0.92, 0.58, 0.58, 1.0]),
    ]:
        with np.load(OUT / (source + ".npz")) as base:
            np.savez(
                OUT / (name + ".npz"),
                w=base["w"] * np.array(gain, np.float32),
                epoch=base["epoch"],
            )


if __name__ == "__main__":
    variants()
