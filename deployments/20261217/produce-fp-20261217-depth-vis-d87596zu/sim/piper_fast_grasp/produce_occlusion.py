"""Current RGB-D evidence for a nearer surface across a tracked fruit.

The reference is a sparse depth footprint. It is never a target or a pose.
"""

from dataclasses import dataclass

import cv2
import numpy as np


def cut_edge(depth, y, x):
    """Detect a nearer surface touching a new colour component, without a prior."""
    x0, y0 = max(0, x.min() - 3), max(0, y.min() - 3)
    crop = depth[y0 : y.max() + 4, x0 : x.max() + 4]
    surface = np.zeros(crop.shape, np.float32)
    surface[y - y0, x - x0] = depth[y, x]
    adjacent = cv2.dilate(surface, np.ones((7, 7), np.uint8))
    ring = (surface == 0) & (adjacent > 0)
    front = ring & (crop > 0.1) & (crop < adjacent - 0.045)
    return front.sum() >= max(36, 0.08 * ring.sum())


@dataclass
class Footprint:
    pixels: tuple
    depth: np.ndarray
    box: tuple
    stamp: float

    @classmethod
    def capture(cls, mask, depth, stamp):
        pixels = np.nonzero(mask)
        return cls(
            pixels, depth[pixels].copy(), cv2.boundingRect(mask.astype(np.uint8)), stamp
        )

    def observe(self, name, rgb, depth):
        z = depth[self.pixels]
        valid = np.isfinite(z) & (z > 0.1)
        near = valid & (z < self.depth - 0.025)
        if near.mean() < 0.04 and valid.mean() > 0.80:
            return None
        # Only the pixels that are still at fruit depth and of the same
        # colour contribute to a visible fragment. Never hallucinate a tip.
        hsv = cv2.cvtColor(rgb[self.pixels][None], cv2.COLOR_RGB2HSV)[0]
        hue, sat, val = hsv.T
        colour = hue < 17 if name == "carrot" else (hue >= 17) & (hue < 32)
        visible = (
            valid & (abs(z - self.depth) < 0.016) & colour & (sat > 95) & (val > 65)
        )
        if visible.sum() < max(90, 0.05 * len(z)):
            return (self.box, 0.0) if near.mean() >= 0.04 else None
        y, x = (axis[visible] for axis in self.pixels)
        box = cv2.boundingRect(np.column_stack((x, y)).astype(np.int32))
        return box, visible.mean()


def mark(name, uid, box, visible):
    if visible:
        return box, None, f"{name}-{uid}  PARTIAL {visible:.0%}", (45, 205, 255)
    return box, None, f"{name}-{uid}  OCCLUDED", (160, 160, 160)


class Foreground:
    def __init__(self):
        self.refs = {}

    def overlay(self, counts, rgb, depth, stamp):
        # Inference is suspended during a stroke. This read-only display
        # path never advances tracking state or provides a robot target.
        for name, ref in self.refs.items():
            if 0 < stamp - ref.stamp <= 3.0:
                evidence = ref.observe(name, rgb, depth)
                if evidence is not None and evidence[1]:
                    yield mark(name, counts[name], *evidence)

    def filter(self, detected, rgb, depth, stamp):
        hidden = {}
        for name, ref in list(self.refs.items()):
            # Allow a pause in inference during the stroke. Only fresh depth
            # evidence can establish occlusion when observation resumes.
            if stamp - ref.stamp > 3.0 or stamp <= ref.stamp:
                del self.refs[name]
                continue
            evidence = ref.observe(name, rgb, depth)
            if evidence is None:
                if name not in detected:
                    del self.refs[name]
                continue
            # A different, disjoint object must be registered on its own.
            # Reject overlapping fragments even if a yellow tip changes class.
            fragments = []
            for n, (mask, _) in detected.items():
                overlap = np.count_nonzero(mask[ref.pixels])
                if overlap > 0.12 * np.count_nonzero(mask):
                    fragments.append(n)
            if name in detected and name not in fragments:
                del self.refs[name]
                continue
            for n in fragments:
                del detected[n]
            hidden[name] = evidence
        return hidden
