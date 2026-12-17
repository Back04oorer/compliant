"""Pack the best per-fruit PPO heads chosen on development rollouts."""

import numpy as np

from . import bench
from .policy import DIM, NAMES, OUT, PRE, load, save


def package():
    heads = {name: load(OUT / f"{name}.npz") for name in ("r17", "r17b", "carrot")}
    options = {}
    for k, w in heads.items():
        if w.shape[1] == DIM:
            heads[k] = np.pad(w, ((0, 0), (0, PRE)))
        options[k] = bench.read(f"dev_{k}")
    layers = []
    selection = {}
    for fruit in NAMES:
        if fruit == "carrot":
            choice = "carrot"
        else:
            ratings = {}
            for name in ("r17", "r17b"):
                s = bench.stats([r for r in options[name] if r["name"] == fruit])
                ratings[name] = (
                    s["ok"]
                    - 0.25 * s["recontact"]
                    - 100 * len(s["hard"])
                    - 20 * s["impulse"]
                )
            choice = max(ratings, key=ratings.get)
        selection[fruit] = choice
        layers.append(heads[choice])
    print(selection)
    bench.write("selection", selection)
    save(OUT / "r17c.npz", np.stack(layers))


if __name__ == "__main__":
    package()
