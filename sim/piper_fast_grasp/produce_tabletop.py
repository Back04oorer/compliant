"""D435 preview-only surface fit. No changes to rendered assets or policy inputs."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .produce_vision import Models
from .produce_layout import CENTER, HALF

# Effective observed Z extent relative to the approximate video meshes.
# Measured from tabletop RGB-D, not physical dimensions for the simulator.
Z_SCALE = {'banana': .50, 'carrot': .65, 'lemon': .72}


def table_plane(depth, K, base):
    """Robust local table z = (xy - CENTER) @ slope + intercept, in metres."""
    v, u = np.mgrid[0:depth.shape[0]:10, 0:depth.shape[1]:10]
    z = depth[::10, ::10]
    rays = np.stack(((u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(z)), -1)
    valid = np.isfinite(z) & (z > .1) & (z < 1.5)
    p = (rays[valid]*z[valid, None]) @ base[:3, :3].T + base[:3, 3]
    p[:, :2] -= CENTER
    area = (np.abs(p[:, :2]) < HALF+.055).all(1)
    p = p[area]
    a = np.column_stack((p[:, :2], np.ones(len(p))))
    keep = abs(p[:, 2]) < .012
    for tolerance in (.006, .004, .004):
        if keep.sum() < max(160, .45*len(p)):
            return None
        plane = np.linalg.lstsq(a[keep], p[keep, 2], rcond=None)[0]
        keep = abs(a@plane - p[:, 2]) < tolerance
    if (keep.sum() < max(160, .45*len(p)) or abs(plane[2]) > .010
            or np.linalg.norm(plane[:2]) > .06
            or np.any(np.ptp(p[keep, :2], axis=0) < 1.5*HALF)):
        return None
    return plane


class PreviewModels(Models):
    """FP supplies center XY and heading. Fit the observed surface near the table."""
    def __init__(self, K, base):
        super().__init__(K, base)
        self.plane = None
        self.support = {}
        for name, tree in self.tree.items():
            scale = np.array([1., 1., Z_SCALE[name]])
            # The support radius also feeds the grasp height. Preserve the
            # calibrated support and fit only the visible banana curvature.
            self.support[name] = -tree.data[:, 2].min()*scale[2]
            if name == 'banana':
                scale[2] = .45
            self.tree[name] = cKDTree(tree.data*scale)
            normal = self.normals[name]/scale
            self.normals[name] = normal/np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)

    def refine(self, name, pose, cloud):
        self.rejection = ''
        if self.plane is None:
            self.rejection = 'TABLE'
            return None
        if not np.isfinite(pose).all():
            self.rejection = 'POSE'
            return None
        slope, z0 = self.plane[:2], self.plane[2]
        xyz = cloud[np.linspace(0, len(cloud)-1, min(900, len(cloud)), dtype=int)]
        # Row-major decimation can repeatedly sample the crown of the banana.
        # Use every current point for banana height and final fit validation.
        surface = cloud if name == 'banana' else xyz
        heights = surface[:, 2] - ((surface[:, :2]-CENTER)@slope + z0)
        radius = self.support[name]
        height = np.percentile(heights, 95)
        if not 1.25*radius < height < 2.8*radius:
            self.rejection = f'HEIGHT {height*1000:.1f}mm'
            return None
        yaw = np.arctan2(pose[1, 0], pose[0, 0])
        pose[:3, :3] = Rotation.from_euler('z', yaw).as_matrix()
        if name == 'carrot':
            # FP renders the full leafy mesh. Recenter the orange root along its axis.
            axis = pose[:2, 0]
            span = (xyz[:, :2]-pose[:2, 3])@axis
            offset = np.mean(np.percentile(span, [2, 98]))
            if abs(offset) > .025:
                self.rejection = 'OFFSET'
                return None
            pose[:2, 3] += offset*axis
            # The tapered root rests lower at the tip.
            pose[:3, :3] = pose[:3, :3] @ Rotation.from_euler('y', -6, degrees=True).as_matrix()
        seed = pose[:2, 3].copy()
        target_z = (seed-CENTER)@slope + z0 + radius
        pose[2, 3] = target_z
        tree = self.tree[name]
        for iteration in range(8):
            # A 900-point sample can alternate sides of the 3 mm gate. Use
            # the entire visible surface for the last two updates and check.
            if name == 'banana' and iteration == 5:
                xyz = cloud
            R = pose[:3, :3]
            local = (xyz-pose[:3, 3]) @ R
            dist, ids = tree.query(local)
            good = dist < .012
            if good.mean() < .65:
                self.rejection = f'FIT {good.mean():.0%}'
                return None
            p, ids = local[good], ids[good]
            normal = self.normals[name][ids]
            error = ((p-tree.data[ids])*normal).sum(1)
            if iteration == 7:
                break
            jac = np.column_stack((normal, np.cross(p, normal)))
            # Huber weights limit silhouette and specular depth outliers.
            weighted = jac.T*np.minimum(1., .003/(abs(error)+1e-9))
            reg = np.diag([20., 20., 180., 1., 1., .012])
            prior = np.zeros(6)
            prior[:3] = R[2]*(target_z-pose[2, 3])
            delta = np.linalg.solve(weighted@jac+reg, weighted@error + reg@prior)
            pose[:3, 3] += R@delta[:3]
            pose[:3, :3] = R@Rotation.from_rotvec(delta[3:]).as_matrix()
        # Validate the final transform on the current frame, never a held pose.
        residual = np.median(abs(error))
        if residual > .003:
            self.rejection = f'ERROR {residual*1000:.1f}mm'
        elif not .010 < pose[2, 3] < .044 or abs(pose[2, 3]-target_z) > .006:
            self.rejection = 'Z'
        elif np.linalg.norm(pose[:2, 3]-seed) > .022:
            self.rejection = 'SHIFT'
        elif np.any(abs(pose[:2, 3]-CENTER) > HALF):
            self.rejection = 'BOUNDS'
        if self.rejection:
            return None
        return pose
