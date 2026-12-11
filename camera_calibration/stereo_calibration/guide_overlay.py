"""Frame-matched movement hints. These drawings never affect capture or fitting."""

import cv2
import numpy as np

from .lenses import normalized_points, project_points
from .poses import board_pose

ADJUST = (56, 67, 215)  # BGR; red current pose.
READY = (92, 155, 22)   # Green target / ready pose.
EDGES = ('top', 'right', 'bottom', 'left')


def turn_pose(r, t, centre, edge_midpoint):
    """Small illustrative turn about the board centre bringing this edge closer.

    This is a direction cue, not the capture target or an accuracy measurement.
    Choose direction in camera coordinates so a rolled board keeps its identity.
    """
    rotation = cv2.Rodrigues(r)[0]
    centre_camera = rotation @ centre + t.reshape(3)
    choices = []
    for angle in (-np.pi / 15, np.pi / 15):
        target_rotation = rotation @ cv2.Rodrigues(np.array([0., angle, 0.]))[0]
        target_t = centre_camera - target_rotation @ centre
        depth = (target_rotation @ edge_midpoint + target_t)[2]
        choices.append((depth, target_rotation, target_t))
    depth, target_rotation, target_t = min(choices, key=lambda choice: choice[0])
    if depth >= (rotation @ edge_midpoint + t.reshape(3))[2]:
        return None
    return cv2.Rodrigues(target_rotation)[0], target_t.reshape(3, 1)


def projected_edges(observation, board, model=None, *, turn_edge=None):
    """Track printed edges; optional left/right turn is a preview-only example."""
    if turn_edge is not None and (model is None or turn_edge not in ('left', 'right')):
        return {}
    w, h = board.columns * board.square_mm, board.rows * board.square_mm
    outline = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], dtype=float)
    samples = np.stack([np.linspace(outline[i], outline[(i + 1) % 4], 17) for i in range(4)])
    objects = board.create().getChessboardCorners()
    result = {}
    for index, eye in enumerate(('left', 'right'), 1):
        ids, pixels = getattr(observation, f'{eye}_ids'), getattr(observation, f'{eye}_points')
        if len(ids) < 4 or np.linalg.matrix_rank(objects[ids, :2] - objects[ids, :2].mean(axis=0)) < 2:
            continue
        try:
            planar = model is None
            if not planar:
                try:
                    normalized_points(pixels, getattr(model, f'K{index}'),
                                      getattr(model, f'D{index}'), lens_model=model.lens_model)
                except ValueError:
                    # Beyond an early provisional model's range: draw the printed edges from the
                    # image alone, as before any fit (a turn example needs the model).
                    if turn_edge is not None:
                        continue
                    planar = True
            if planar:
                H, _ = cv2.findHomography(objects[ids, :2], pixels, method=0)
                if H is None:
                    continue
                projected = cv2.perspectiveTransform(samples[:, :, :2].reshape(1, -1, 2), H)
            else:
                K, D = getattr(model, f'K{index}'), getattr(model, f'D{index}')
                r, t = board_pose(objects[ids], pixels, K, D, lens_model=model.lens_model)
                if turn_edge is not None:
                    pose = turn_pose(r, t, np.array([w / 2, h / 2, 0.]),
                                     samples[EDGES.index(turn_edge), 8])
                    if pose is None:
                        continue
                    r, t = pose
                if np.any((outline @ cv2.Rodrigues(r)[0].T + t.reshape(3))[:, 2] <= 0):
                    continue
                projected = project_points(samples.reshape(-1, 3), r, t, K, D,
                                           lens_model=model.lens_model)[0]
            if np.isfinite(projected).all():
                result[eye] = dict(zip(EDGES, projected.reshape(4, -1, 2)))
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            continue  # A missing drawing must never stop acquisition or invent an edge.
    return result


def draw_guidance(views, observation, board, model, adjustment, goal):
    kind = adjustment.get('kind')
    if not goal or kind == 'unavailable':
        return
    ready = kind == 'ready'
    edge = adjustment.get('edge') if kind == 'tilt' else goal.kind if ready and goal.kind in EDGES else None
    colour = READY if ready else ADJUST
    paths = projected_edges(observation, board, model)
    targets = (projected_edges(observation, board, model, turn_edge=edge)
               if kind == 'tilt' and edge in ('left', 'right') else {})
    thickness = max(3, round(observation.image_size[0] / 160))
    for view, eye in zip(views, ('left', 'right')):
        if eye in targets and eye in paths:
            # A faint future edge and directional arrow, never an up/down cue.
            overlay = view.copy()
            target = targets[eye][edge]
            bounded = np.clip(target, -4 * np.array(observation.image_size),
                              5 * np.array(observation.image_size))
            cv2.polylines(overlay, [np.rint(bounded).astype(np.int32)], False,
                          READY, max(2, thickness // 2), cv2.LINE_AA)
            start, end = paths[eye][edge][8], target[8]
            if np.linalg.norm(end - start) >= 4:
                points = np.clip([start, end], [0, 0], np.array(observation.image_size) - 1)
                cv2.arrowedLine(overlay, *map(tuple, np.rint(points).astype(int)), READY,
                                max(2, thickness // 2), cv2.LINE_AA, tipLength=.3)
            cv2.addWeighted(overlay, .3, view, .7, 0, dst=view)
        for name, path in paths.get(eye, {}).items():
            if edge and name != edge:
                continue
            # Clip before integer conversion; OpenCV clips lines at the image boundary.
            bounded = np.clip(path, -4 * np.array(observation.image_size), 5 * np.array(observation.image_size))
            points = np.rint(bounded).astype(np.int32)
            cv2.polylines(view, [points], False, (245, 245, 245), thickness + 4, cv2.LINE_AA)
            cv2.polylines(view, [points], False, colour, thickness, cv2.LINE_AA)
        if edge and eye in paths:
            point = paths[eye][edge][len(paths[eye][edge]) // 2]
            label = f'{edge.upper()} EDGE' + (' - READY' if ready else
                                             ' TOWARD CAMERA' if eye in targets else '')
            scale = max(.55, observation.image_size[0] / 1800)
            label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
            x = int(np.clip(point[0], 5, max(5, view.shape[1] - label_width - 5)))
            y = int(np.clip(point[1] - 16, 25, view.shape[0] - 10))
            cv2.putText(view, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (245, 245, 245), 5, cv2.LINE_AA)
            cv2.putText(view, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        colour, 2, cv2.LINE_AA)
