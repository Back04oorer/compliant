"""Compare identical first/second cases. Keep failures in completion counts."""

import json

import numpy as np

from scripts.produce_coast22.evaluate import assess

from . import bench as b


def read(group, name):
    return json.loads((b.OUT / f"{group}_{name}.json").read_text())


def matched(groups, name):
    old = [row for g in groups for row in read(g, "r23")]
    new = [row for g in groups for row in read(g, name)]
    for rows in zip(old, new, strict=True):
        for a, c in zip(*rows):
            assert (a["seed"], a["profile"]) == (c["seed"], c["profile"])
    return old, new


def report(groups, name="r24"):
    data = matched(groups, name)
    result = {"first": [assess([r[0] for r in seq]) for seq in data]}
    same = [i for i, rows in enumerate(zip(*data)) if all(r[0]["ok"] for r in rows)]
    result["common_first"] = len(same)

    def measure(indices, fn):
        return np.array([[fn(seq[i]) for i in indices] for seq in data], dtype=float)

    def mean(indices, fn):
        return measure(indices, fn).mean(axis=1)

    def first(key):
        return mean(same, lambda r: r[0]["post"][key])

    for key in (
        "stop",
        "offset",
        "travel",
        "expected",
        "blocked",
        "end",
        "endq",
        "brake",
        "jerk",
        "slow",
        "dip",
        "back",
        "open_duration",
    ):
        result[key] = first(key)
    for key in ("distance", "total", "tipjerk", "work", "margin"):
        result[key] = mean(same, lambda r, key=key: r[0][key])
    if all("mount_gap" in seq[i][0]["post"] for seq in data for i in same):
        for key in ("table_gap", "mount_gap"):
            values = measure(same, lambda r, key=key: r[0]["post"][key])
            result[key] = np.percentile(values, [0, 5, 50], axis=1)
    result["stop_percentiles"] = np.percentile(
        measure(same, lambda r: r[0]["post"]["stop"]), [5, 50, 95], axis=1
    )
    result["offset_percentiles"] = np.percentile(
        measure(same, lambda r: r[0]["post"]["offset"]), [5, 50, 95], axis=1
    )
    offsets = measure(same, lambda r: r[0]["post"]["offset"])
    result["within_15cm"] = np.sum(offsets <= 0.15, axis=1)
    result["max_blocked"] = measure(same, lambda r: r[0]["post"]["blocked"]).max(axis=1)
    if groups == ["single"]:
        return result
    result["second"] = [assess([r[1] for r in seq if len(r) == 2]) for seq in data]
    swung = [i for i in same if all(seq[i][1]["swing"] for seq in data)]
    result["common_swing"] = len(swung)
    result["common_recontact"] = measure(swung, lambda r: r[1]["recontact"]).sum(axis=1)
    result["gained_lost"] = [
        sum(data[k][i][1]["ok"] and not data[1 - k][i][1]["ok"] for i in same)
        for k in (1, 0)
    ]
    finished = [i for i in same if all(seq[i][1]["ok"] for seq in data)]
    result["common_both"] = len(finished)
    result["total_pair_s"] = mean(finished, lambda r: r[0]["total"] + r[1]["total"])
    clean = [i for i in finished if all(not seq[i][1]["retries"] for seq in data)]
    result["clean_next"] = len(clean)
    for key in ("pick", "reach", "down"):
        result[key] = mean(clean, lambda r, key=key: r[1]["timing"][key])
    result["recover"] = mean(clean, lambda r: r[0]["post"]["travel"])
    result["approach"] = mean(clean, lambda r: r[1]["approach"])
    result["until_probe"] = mean(
        clean, lambda r: r[0]["post"]["open_duration"] + r[1]["timing"]["pick"] / 1000
    )

    def full(r):
        return r[0]["post"]["travel"] + r[1]["approach"]

    result["combined"] = mean(clean, full)
    for key, fn in [
        ("combined", full),
        ("pick", lambda r: r[1]["timing"]["pick"]),
        ("approach", lambda r: r[1]["approach"]),
    ]:
        a, c = measure(clean, fn)
        diff = c - a
        rng = np.random.default_rng(295)
        boot = rng.choice(diff, (3000, len(diff)), replace=True).mean(1)
        result[key + "_delta_ci"] = np.percentile(boot, [2.5, 97.5])
        result[key + "_improved"] = np.count_nonzero(diff < 0)
    result["by_kind"] = {
        kind: [
            assess([r[1] for r in seq if len(r) == 2 and r[1]["name"] == kind])
            for seq in data
        ]
        for kind in ("banana", "carrot", "lemon")
    }
    return result


if __name__ == "__main__":
    for groups in (["repeat"], ["new"], ["single"], ["repeat", "new"], ["blind"]):
        if not (b.OUT / f"{groups[0]}_r24.json").exists():
            continue
        result = report(groups)
        b.save("summary_" + "_".join(groups) + ".json", result)
        for key in (
            "common_first",
            "common_both",
            "clean_next",
            "stop",
            "offset",
            "recover",
            "approach",
            "combined",
            "pick",
            "total_pair_s",
        ):
            if key in result:
                print(groups, key, result[key])
