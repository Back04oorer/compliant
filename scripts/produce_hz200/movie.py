"""Render paired regular-clock test and shifted-object retry at real time."""

import subprocess
from unittest.mock import patch

from scripts.produce_rate import movie

from . import bench
from .audit import weights
from .compare import OUT, good


def capture(task, key):
    frames = []
    original = bench.physics.Bench.run

    def record(self, *args, **kwargs):
        hook = kwargs["capture"]

        def sample(t, phase, row):
            hook(t, phase, row)
            frames.append(
                (t, t.d.qpos.copy(), phase, t.d.ctrl[:7].copy(), t.d.qpos[t.pos].copy())
            )

        return original(self, *args, **dict(kwargs, capture=sample))

    net = weights("100" if key == "base" else "selected")
    with patch.object(bench.physics.Bench, "run", record):
        result = bench.run((task, net, "mix"))
    print(
        result["seed"],
        key,
        result["profile"],
        result["status"],
        result["retries"],
        result["distance"],
    )
    assert good(result) and result["profile"] == "fixed"
    return frames[: result["n"]], result


def render():
    bench.init()
    cases = bench.base.cases(480, 114679, 231000000, 0.15)
    shifted = bench.base.shifted(7112, 216500000, 2)
    args = [
        ".venv-lift/bin/ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1448x748",
        "-r",
        "40",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "selected.mp4"),
    ]
    with (
        subprocess.Popen(args, stdin=subprocess.PIPE) as enc,
        patch.object(movie, "capture", capture),
    ):
        movie.show(cases[36], enc, "香蕉抓抛")
        movie.show(cases[14], enc, "柠檬抓抛")
        movie.show(shifted[14], enc, "胡萝卜偏移重抓")
    if enc.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    render()
