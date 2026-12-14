"""FoundationPose observations for the untextured Lift20 box and a calibrated MuJoCo camera."""
from time import perf_counter

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation


# All proper axis-preserving symmetries of a cuboid with three different side lengths.
BOX_SYMMETRIES = np.stack([np.diag(axes) for axes in (
    (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))])

CUBE_SYMMETRIES = Rotation.create_group("O").as_matrix().round()


def box_mask(seg, box_id):
    mask = (seg[:, :, 0] == box_id) & (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
    # On GPU, object-ID images may contain isolated matching pixels along distant
    # edges. FoundationPose initializes translation from the full mask's extrema.
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return mask
    sizes = np.bincount(labels.ravel())
    return labels == (1 + np.argmax(sizes[1:]))


def policy_pose(camera_from_box, world_from_camera, previous_quat, symmetries=BOX_SYMMETRIES):
    """Pick the upright, near-zero-yaw branch initially, then the nearest temporal branch."""
    world = world_from_camera @ camera_from_box
    if not np.isfinite(world).all() or camera_from_box[2, 3] <= 0:
        raise ValueError("FoundationPose returned an invalid camera-frame pose")
    candidates = np.empty((len(symmetries), 4))
    for quat, symmetry in zip(candidates, symmetries):
        rot = world[:3, :3] @ symmetry
        mujoco.mju_mat2Quat(quat, rot.ravel())
    reference = previous_quat if previous_quat is not None else np.array([1., 0., 0., 0.])
    dots = candidates @ reference
    index = np.argmax(np.abs(dots))
    quat = candidates[index] if dots[index] >= 0 else -candidates[index]
    return np.concatenate((world[:3, 3], quat)).astype(np.float32)


def camera_intrinsics(model, camera_id, width, height):
    """Recover OpenCV pixel intrinsics for the MuJoCo rendering viewport."""
    sensor = model.cam_sensorsize[camera_id]
    if np.all(sensor > 0):
        scale = np.array([width, height]) / sensor
        fx, fy = model.cam_intrinsic[camera_id, :2] * scale
        cx, cy = (np.array([width, height])-1)/2 - model.cam_intrinsic[camera_id, 2:] * scale
    else:
        fx = fy = height / (2 * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2))
        cx, cy = (width-1)/2, (height-1)/2
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


class BoxTracker:
    def __init__(self, env, renderer, camera, debug_dir):
        import trimesh
        import nvdiffrast.torch as dr
        from estimater import FoundationPose

        self.env = env
        self.renderer = renderer
        self.camera = env.model.camera(camera).id
        width, height = renderer.width, renderer.height
        self.K = camera_intrinsics(env.model, self.camera, width, height)
        mesh_id = env.model.geom_dataid[env.box]
        if mesh_id >= 0:
            file_offset = env.model.mesh_pathadr[mesh_id]
            mesh_path = env.model.paths[file_offset:].split(b'\0', 1)[0].decode()
            mesh = trimesh.load_mesh(mesh_path)
        else:
            mesh = trimesh.creation.box(extents=2 * env.box_half_extents)
        self.symmetries = CUBE_SYMMETRIES if np.allclose(env.box_half_extents, env.box_half_extents[0]) else BOX_SYMMETRIES
        mesh.visual.vertex_colors = np.broadcast_to(
            (255 * env.model.geom_rgba[env.box]).astype(np.uint8), (len(mesh.vertices), 4)).copy()
        symmetries = np.repeat(np.eye(4)[None], len(self.symmetries), axis=0)
        symmetries[:, :3, :3] = self.symmetries
        self.estimator = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                                       mesh=mesh, symmetry_tfs=symmetries, glctx=dr.RasterizeCudaContext(),
                                       debug=0, debug_dir=str(debug_dir))
        self.previous_quat = None

    def render_rgbd(self):
        env, renderer = self.env, self.renderer
        renderer.update_scene(env.data, camera=self.camera)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render()
        finally:
            renderer.disable_depth_rendering()
        far = env.model.vis.map.zfar * env.model.stat.extent
        depth[(depth >= far * .999) | ~np.isfinite(depth)] = 0.
        return rgb, depth

    def world_from_camera(self):
        data = self.env.data
        transform = np.eye(4)
        # OpenCV camera (+x right, +y down, +z forward) to MuJoCo camera axes.
        transform[:3, :3] = data.cam_xmat[self.camera].reshape(3, 3) @ np.diag([1., -1., -1.])
        transform[:3, 3] = data.cam_xpos[self.camera]
        return transform

    def estimate(self, initial=False):
        env, renderer = self.env, self.renderer
        rgb, depth = self.render_rgbd()
        if initial:
            self.previous_quat = None
            self.estimator.pose_last = None
            renderer.enable_segmentation_rendering()
            try:
                seg = renderer.render()
            finally:
                renderer.disable_segmentation_rendering()
            mask = box_mask(seg, env.box)
            if np.count_nonzero(mask & (depth > 0)) < 4:
                raise ValueError("Box has too few visible depth pixels to register")
        start = perf_counter()
        if initial:
            pose = self.estimator.register(K=self.K, rgb=rgb, depth=depth, ob_mask=mask, iteration=5)
            if self.estimator.pose_last is None:
                raise ValueError("FoundationPose could not initialize tracking")
        else:
            pose = self.estimator.track_one(rgb=rgb, depth=depth, K=self.K, iteration=2)
        ms = 1000 * (perf_counter() - start)
        observation = policy_pose(pose, self.world_from_camera(), self.previous_quat, self.symmetries)
        self.previous_quat = observation[3:].copy()
        return observation, ms
