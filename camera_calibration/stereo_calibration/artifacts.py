"""Model-tagged intrinsic artifacts shared by offline tools and legacy entry points."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lenses import check_lens, check_model


def image_size(value):
    raw = np.asarray(value).ravel()
    if (
        len(raw) != 2
        or raw.dtype.kind not in "iuf"
        or not np.isfinite(raw).all()
        or np.any(raw <= 0)
        or np.any(raw != np.floor(raw))
    ):
        raise ValueError("Calibration image size must contain two positive integers.")
    return tuple(int(x) for x in raw)


@dataclass
class Intrinsics:
    K: np.ndarray
    D: np.ndarray
    image_size: tuple[int, int]
    lens_model: str
    rms: float = 0.0
    # Off-axis angle (deg) the training data qualified (fisheye); None: the full 90 deg.
    qualified_deg: float | None = None

    def save(self, path):
        check_lens(self.K, self.D, self.image_size, self.lens_model, self.qualified_deg)
        np.savez(
            path,
            mtx=self.K,
            dist=self.D,
            model=self.lens_model,
            image_size=self.image_size,
            rms=self.rms,
            **({} if self.qualified_deg is None else {"qualified_deg": self.qualified_deg}),
        )


def load_intrinsic(path, *, expected_size=None, lens_model=None):
    with np.load(Path(path), allow_pickle=False) as data:
        stored = str(data["model"].item()) if "model" in data else None
        if not stored and lens_model is None:
            raise ValueError(
                "Untagged intrinsics: explicitly supply --model; coefficient count is ambiguous."
            )
        if stored and lens_model and stored != lens_model:
            raise ValueError(f"Lens model mismatch: file is {stored}, requested {lens_model}.")
        model = check_model(stored or lens_model)
        if "image_size" not in data:
            raise ValueError("Intrinsics must declare their original image size.")
        size = image_size(data["image_size"])
        if len(size) != 2 or min(size) <= 0 or (expected_size and size != tuple(expected_size)):
            raise ValueError(f"Intrinsics image size {size} does not match {expected_size}.")
        K = np.asarray(data["mtx"], dtype=float)
        D = np.asarray(data["dist"], dtype=float).reshape(-1, 1)
        qualified = float(data["qualified_deg"].item()) if "qualified_deg" in data else None
        check_lens(K, D, size, model, qualified)
        rms = float(data["rms"].item()) if "rms" in data else 0.0
    return Intrinsics(K, D, size, model, rms, qualified)


def load_intrinsics(path, expected_size=None, *, lens_model=None):
    """Historical two-array interface, with explicit model and resolution checks."""
    value = load_intrinsic(path, expected_size=expected_size, lens_model=lens_model)
    return value.K, value.D


def load_stereo(path, *, lens_model=None):
    from .calibration import Calibration

    with np.load(path, allow_pickle=False) as data:
        stored = str(data["model"].item()) if "model" in data else None
        if not stored and lens_model is None:
            raise ValueError("Untagged stereo parameters require an explicit --model.")
        if stored and lens_model and stored != lens_model:
            raise ValueError("Lens model mismatch between file and requested model.")
        if "length_unit" in data and str(data["length_unit"].item()) != "mm":
            raise ValueError("Expected millimetre translation units.")
        if (
            "translation_convention" in data
            and str(data["translation_convention"].item()) != "X_right=R*X_left+T"
        ):
            raise ValueError("Unsupported stereo transform convention.")
        values = {
            key: np.asarray(data[key], dtype=float)
            for key in ("K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q")
        }
        value = Calibration(
            image_size(data["image_size"]),
            **values,
            rms=tuple(data["rms"]) if "rms" in data else (0.0, 0.0, 0.0),
            lens_model=stored or lens_model,
            qualified_deg=(tuple(float(v) for v in data["qualified_deg"])
                           if "qualified_deg" in data else None),
        )
    value.check()
    return value
