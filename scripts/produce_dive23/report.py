"""Keep selection, holdout, and two-pick results separate. Rebuild aggregate comparisons."""

import numpy as np

from .bench import save
from .evaluate import read, summary


def merge(labels):
    return [r for name in labels for r in read(name + ".json")]


def compare(a, c):
    data = summary(a, c)
    common = [
        i for i, (r, s) in enumerate(zip(a, c, strict=True)) if r["ok"] and s["ok"]
    ]
    data["paired_success"] = len(common)
    data["paired_success_time"] = [
        np.mean([ls[i]["total"] for i in common]) for ls in (a, c)
    ]
    data["ok_time"] = [np.mean([r["total"] for r in ls if r["ok"]]) for ls in (a, c)]
    return data


if __name__ == "__main__":
    for filename, labels in [
        ("selection", [["same_r22", "fresh_r22"], ["same_probe", "fresh_probe"]]),
        (
            "all_single",
            [
                ["same_r22", "fresh_r22", "holdout_r22"],
                ["same_probe", "fresh_probe", "holdout_r23"],
            ],
        ),
    ]:
        results = {}
        a, c = map(merge, labels)
        for fruit in ("all", "banana", "carrot", "lemon"):
            groups = [[r for r in ls if fruit in ("all", r["name"])] for ls in (a, c)]
            results[fruit] = compare(*groups)
        save(filename + ".json", results)
        print(
            filename,
            results["all"]["pairs"],
            results["all"]["down"],
            results["all"]["ok_time"],
        )
