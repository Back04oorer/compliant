"""Tabletop RGB-D tracking. Input is an aligned RGB image and optical depth in metres."""
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .produce_layout import CENTER, HALF, BOUNDS

NAMES = tuple(BOUNDS)
ASSETS = Path(__file__).resolve().parents[1]/'assets'


def detections(rgb, depth, K, base, *, preview=False, fragments=None):
    """Keep only elevated, saturated components inside the replenishment mat."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = cv2.split(hsv)
    # Preview can show a prop straddling the mat. Policy inputs keep the trained bounds.
    bounds = HALF + .105 if preview else HALF
    red_min, yellow_min, green_min = (0, 17, 32) if preview else (5, 21, 43)
    v, u = np.where((hue >= red_min) & (hue < 55) & (sat > 95) & (val > 65)
                    & np.isfinite(depth) & (depth > .1) & (depth < 1.5))
    z = depth[v, u]
    points = np.column_stack(((u-K[0, 2])*z/K[0, 0], (v-K[1, 2])*z/K[1, 1], z))
    points = points @ base[:3, :3].T + base[:3, 3]
    valid = ((np.abs(points[:, :2]-CENTER) <= bounds).all(1)
             & (points[:, 2] > .007) & (points[:, 2] < .075))
    v, u, points = v[valid], u[valid], points[valid]
    h = hue[v, u]
    found = {}
    yellow = (h >= yellow_min) & (h < green_min)
    # Green carrot leaves shift toward yellow under auto white balance.
    # Fit only the orange root and keep leaves out of the lemon candidates.
    root = h < yellow_min if preview else ~yellow
    for orange, keep in ((True, root), (False, yellow)):
        im = np.zeros(depth.shape, np.uint8)
        im[v[keep], u[keep]] = 1
        blobs = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, ids, stats, _ = cv2.connectedComponentsWithStats(blobs)
        for i in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] > 480)+1:
            idx = keep & (ids[v, u] == i)
            cloud = points[idx]
            if len(cloud) < 450:
                continue
            if preview and fragments is not None:
                from .produce_occlusion import cut_edge
                if cut_edge(depth, v[idx], u[idx]):
                    # A truncated banana can have the length of a lemon.
                    # Keep only a display hint until the outline clears.
                    fragments.append((tuple(int(a) for a in stats[i,:4]), orange))
                    continue
            # Metric length separates the yellow props even under foreshortening.
            axis = np.linalg.eigh(np.cov(cloud[:, :2].T))[1][:, -1]
            along = cloud[:, :2] @ axis
            length = np.ptp(np.percentile(along, [1, 99])) if preview else np.ptp(along)
            banana_min, banana_max = (.125, .245) if preview else (.146, .232)
            lemon_max, lemon_height = (.119, .032) if preview else (.100, .048)
            if orange:
                if not .114 < length < .254 or np.mean(h[idx] < yellow_min) < .48:
                    continue
                name = 'carrot'
            elif banana_min < length < banana_max:
                name = 'banana'
            elif .062 < length < lemon_max and np.percentile(cloud[:, 2], 95) > lemon_height:
                name = 'lemon'
            else:
                continue
            mask = np.zeros_like(im, dtype=bool)
            mask[v[idx], u[idx]] = True
            # Ambiguous same-class detections must not silently overwrite an ID.
            found[name] = None if name in found else (mask, cloud)
    return {k: val for k, val in found.items() if val is not None}


class Models:
    """Share network weights and rasterizer, never the per-mesh tracking state."""
    def __init__(self, K, base):
        import torch
        import trimesh
        import nvdiffrast.torch as dr
        from estimater import FoundationPose
        logging.disable(logging.INFO)
        self.K = np.asarray(K, dtype=np.float32)
        self.base = np.asarray(base, dtype=float)
        self.est, self.tree, self.normals = {}, {}, {}
        shared = dict(glctx=dr.RasterizeCudaContext(), debug=0, debug_dir='outputs/produce_fp')
        # Tabletop registrations only, sample the full turn including reversed carrots.
        grid = np.tile(np.eye(4), (24, 1, 1))
        grid[:, :3, :3] = self.base[:3, :3].T @ Rotation.from_euler(
            'z', np.arange(24)[:, None]*np.pi/12).as_matrix()
        for name in NAMES:
            path = ASSETS/('plastic_lemon' if name == 'lemon' else 'plastic_produce')
            mesh = trimesh.load_mesh(path/f'{name}.obj', process=False)
            self.tree[name] = cKDTree(mesh.vertices)
            self.normals[name] = np.asarray(mesh.vertex_normals)
            fp = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                                mesh=mesh, **shared)
            fp.rot_grid = torch.as_tensor(grid, dtype=torch.float32, device='cuda')
            fp.diameter = float(fp.diameter)
            self.est[name] = fp
            shared.update(scorer=fp.scorer, refiner=fp.refiner)

    def refine(self, name, pose, cloud):
        """Local point-to-plane correction on the visible part of the FP pose."""
        tree = self.tree[name]
        xyz = cloud[::max(1, len(cloud)//650)]
        for _ in range(6):
            local = (xyz-pose[:3, 3]) @ pose[:3, :3]
            dist, ids = tree.query(local)
            good = dist < .012
            if good.mean() < .65:
                return None
            p, ids = local[good], ids[good]
            normal = self.normals[name][ids]
            error = ((p-tree.data[ids])*normal).sum(1)
            jac = np.column_stack((normal, np.cross(p, normal)))
            reg = np.diag([1., 1., 1., .012, .012, .012])
            delta = np.linalg.solve(jac.T@jac+reg, jac.T@error)
            pose[:3, 3] += pose[:3, :3] @ delta[:3]
            pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(delta[3:]).as_matrix()
            if np.linalg.norm(delta[:3]) < .00003 and np.linalg.norm(delta[3:]) < .001:
                break
        if (np.median(abs(error)) > .003 or not .010 < pose[2, 3] < .044
                or np.any(abs(pose[:2, 3]-CENTER) > HALF)):
            return None
        return pose

    def measure(self, name, rgb, depth, detection, initial):
        import torch
        fp = self.est[name]
        mask, cloud = detection
        previous = fp.pose_last
        if initial:
            fp.pose_last = None
            T = fp.register(K=self.K, rgb=rgb, depth=depth, ob_mask=mask, iteration=5)
        else:
            T = fp.track_one(K=self.K, rgb=rgb, depth=depth, iteration=1)
        pose = None
        if fp.pose_last is not None and np.isfinite(T).all() and T[2, 3] > 0:
            pose = self.refine(name, self.base @ T, cloud)
        if pose is None:
            fp.pose_last = previous
            return None
        centered = np.linalg.solve(self.base, pose)
        centered[:3, 3] += centered[:3, :3] @ fp.model_center
        fp.pose_last = torch.as_tensor(centered, device='cuda', dtype=torch.float32)
        return pose


@dataclass
class Track:
    uid: str
    pose: np.ndarray
    stamp: float
    hits: int = 1
    misses: int = 0

    def xyza(self):
        return self.pose[:3, 3].copy(), np.arctan2(self.pose[1, 0], self.pose[0, 0])


class Tracker:
    def __init__(self, models):
        self.models = models
        self.tracks = {}
        self.serial = dict.fromkeys(NAMES, 0)
        self.held = None
        self.stamp = -np.inf
        self.events = []
        self.elapsed = []
        self.updates_while_held = dict.fromkeys(NAMES, 0)

    def ready(self, now):
        return {n for n, t in self.tracks.items() if n != self.held and not t.misses
                and t.hits >= 2 and 0 <= now-t.stamp <= .20}

    def grasp(self, name):
        if self.held or name not in self.tracks:
            raise ValueError('Grasp needs a registered target')
        self.held = name
        self.events.append(('grasp', self.tracks[name].uid))

    def release(self, name):
        if self.held != name:
            raise ValueError('Release ID mismatch')
        self.events.append(('release', self.tracks.pop(name).uid))
        self.held = None

    def request(self):
        # Capture immutable IDs before submitting GPU work. The control thread owns tracks.
        request = {}
        for name in NAMES:
            if name != self.held:
                tr = self.tracks.get(name)
                request[name] = (tr.uid if tr else None, tr is None or tr.misses >= 2)
        return request

    def process(self, rgb, depth, stamp, request):
        start = perf_counter()
        det = detections(rgb, depth, self.models.K, self.models.base)
        poses = {}
        for name, (uid, reset) in request.items():
            pose = self.models.measure(name, rgb, depth, det[name], reset) if name in det else None
            poses[name] = (uid, pose)
        return stamp, poses, 1000*(perf_counter()-start)

    def update(self, rgb, depth, stamp):
        self.accept(*self.process(rgb, depth, stamp, self.request()))

    def accept(self, stamp, poses, elapsed):
        if not np.isfinite(stamp) or stamp <= self.stamp:
            raise ValueError('Non-monotonic capture time')
        self.stamp = stamp
        for name, (uid, pose) in poses.items():
            old = self.tracks.get(name)
            if name == self.held or uid != (old.uid if old else None):
                continue
            if pose is None:
                if old:
                    old.hits = 0
                    old.misses += 1
                    if stamp-old.stamp > .5:
                        self.events.append(('lost', self.tracks.pop(name).uid))
                continue
            if self.held is not None and self.held not in poses:
                self.updates_while_held[name] += 1
            distance = np.inf if old is None else np.linalg.norm(old.pose[:3, 3]-pose[:3, 3])
            if distance > .025:
                self.serial[name] += 1
                t = Track(f'{name}-{self.serial[name]}', pose, stamp)
                self.tracks[name] = t
                self.events.append(('register', t.uid))
            else:
                angle = np.arctan2(pose[1, 0], pose[0, 0])
                stable = distance < .005 and np.cos(angle-old.xyza()[1]) > .995
                old.hits = old.hits+1 if stable else 1
                old.pose, old.stamp, old.misses = pose, stamp, 0
        self.elapsed.append(elapsed)
