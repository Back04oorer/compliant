"""Preview rendering is presentation only; saved images are never annotated or resized."""

import cv2
import numpy as np

from .guidance import position_radius
from .guide_overlay import draw_guidance
from .lenses import rectify_maps


class Preview:
    def __init__(self):
        self.model = None
        self.maps = None

    def render(self, frame, observation, signature, goal, camera, model=None, *, rectified=False,
               board=None, adjustment=None, placements=(), rings=()):
        """``placements``: normalized left-image centres where the board has rested;
        ``rings``: their spacing radii in pixels while new spaced placements are requested."""
        width = frame.shape[1] // 2
        views = [frame[:, :width].copy(), frame[:, width:].copy()]
        if camera.swap:
            views.reverse()
        raw = [view.copy() for view in views]
        if len(rings):
            # Spacing rings: a new resting placement must have its centre outside every one.
            shade = raw[0].copy()
            for (x, y), radius in zip(placements, rings):
                centre = tuple(np.rint(np.asarray([x, y]) * camera.eye_size).astype(int))
                cv2.circle(shade, centre, max(1, round(radius)), (150, 150, 150), -1, cv2.LINE_AA)
            cv2.addWeighted(shade, 0.22, raw[0], 0.78, 0, dst=raw[0])
            for (x, y), radius in zip(placements, rings):
                centre = tuple(np.rint(np.asarray([x, y]) * camera.eye_size).astype(int))
                cv2.circle(raw[0], centre, max(1, round(radius)), (170, 170, 170), 2, cv2.LINE_AA)
        if goal is not None and goal.target:
            # Goals are evaluated in the left image. Equal pixels in the two images
            # do not identify a common physical position, so do not duplicate this cue.
            target = tuple(np.rint(np.asarray(goal.target) * camera.eye_size).astype(int))
            radius = max(1, round(goal.radius if goal.radius is not None
                                  else position_radius(camera.eye_size)))
            overlay = raw[0].copy()
            cv2.circle(overlay, target, radius, (245, 190, 30), -1)
            cv2.addWeighted(overlay, 0.12, raw[0], 0.88, 0, dst=raw[0])
            cv2.circle(raw[0], target, radius, (245, 190, 30), 2, cv2.LINE_AA)
            cv2.circle(raw[0], target, 3, (245, 190, 30), -1, cv2.LINE_AA)
        if len(placements):
            # Where the board has already rested, numbered, joined into the covered area.
            points = np.rint(np.asarray(placements) * camera.eye_size).astype(np.int32)
            if len(points) >= 3:
                hull = cv2.convexHull(points)
                cv2.polylines(raw[0], [hull], True, (90, 200, 90), 2, cv2.LINE_AA)
            for number, point in enumerate(points, start=1):
                cv2.circle(raw[0], tuple(point), 13, (90, 200, 90), -1, cv2.LINE_AA)
                cv2.putText(raw[0], str(number), tuple(point + [-6, 6]), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 2, cv2.LINE_AA)
        common, _, _ = observation.common()
        for view, eye in zip(raw, ("left", "right")):
            for point, corner_id in zip(
                getattr(observation, f"{eye}_points"), getattr(observation, f"{eye}_ids")
            ):
                colour = (120, 215, 70) if corner_id in common else (0, 190, 255)
                cv2.circle(view, tuple(np.rint(point).astype(int)), 4, colour, 2)
        if signature:
            polygon = np.rint(signature["outline"]).astype(np.int32)
            if len(polygon) and board is None:
                cv2.polylines(raw[0], [polygon], True, (240, 195, 60), 2)
            centre = tuple(
                np.rint(np.asarray([signature["x"], signature["y"]]) * camera.eye_size).astype(int)
            )
            cv2.drawMarker(raw[0], centre, (255, 255, 255), cv2.MARKER_CROSS, 32, 3, cv2.LINE_AA)
            if board is not None and adjustment:
                draw_guidance(raw, observation, board, model, adjustment, goal)
        result = {"raw": self.encode(np.hstack(raw))}
        if model is not None and rectified:
            if self.model is not model:
                self.maps = [
                    rectify_maps(K, D, R, P, camera.eye_size, cv2.CV_16SC2, lens_model=model.lens_model)
                    for K, D, R, P in (
                        (model.K1, model.D1, model.R1, model.P1),
                        (model.K2, model.D2, model.R2, model.P2),
                    )
                ]
                self.model = model
            corrected = [
                cv2.remap(view, *maps, cv2.INTER_LINEAR) for view, maps in zip(views, self.maps)
            ]
            for view in corrected:
                for y in range(40, view.shape[0], 40):
                    cv2.line(view, (0, y), (view.shape[1], y), (100, 185, 110), 1)
            result["rectified"] = self.encode(np.hstack(corrected))
        return result

    @staticmethod
    def encode(image):
        if image.shape[1] > 1600:
            image = cv2.resize(image, (1600, round(image.shape[0] * 1600 / image.shape[1])))
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise OSError("Preview encoding failed.")
        return encoded.tobytes()
