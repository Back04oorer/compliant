"""Camera-only CUDA acceleration for the pinned FoundationPose refiner."""
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _nearest(query, vertices, result, N: tl.constexpr, BLOCK: tl.constexpr):
    # One program per observed point. Reduce tiles before reducing across lanes.
    i = tl.program_id(0)
    a = tl.load(query + 3*i)
    b = tl.load(query + 3*i + 1)
    c = tl.load(query + 3*i + 2)
    lane = tl.arange(0, BLOCK)
    best = tl.full((BLOCK,), float("inf"), tl.float32)
    ids = tl.zeros((BLOCK,), tl.int32)
    for k in range(0, tl.cdiv(N, BLOCK)):
        j = k*BLOCK + lane
        x = tl.load(vertices + j, j < N, other=0.) - a
        y = tl.load(vertices + N + j, j < N, other=0.) - b
        z = tl.load(vertices + 2*N + j, j < N, other=0.) - c
        d = tl.where(j < N, x*x + y*y + z*z, float("inf"))
        ids = tl.where(d < best, j, ids)
        best = tl.minimum(best, d)
    distance = tl.min(best, axis=0)
    index = tl.min(tl.where(best == distance, ids, N), axis=0)
    tl.store(result + i, index)


class CudaNearest:
    """Only replace nearest-vertex search. Keep ICP residuals and gates in float64."""
    def __init__(self, tree):
        self.data = tree.data
        self.vertices = torch.tensor(self.data.T.copy(), device='cuda', dtype=torch.float32)

    def query(self, points):
        q = torch.as_tensor(points, device='cuda', dtype=torch.float32).contiguous()
        out = torch.empty(len(q), dtype=torch.int32, device='cuda')
        _nearest[(len(q),)](q, self.vertices, out, self.vertices.shape[1], 1024)
        ids = out.cpu().numpy()
        return np.linalg.norm(points-self.data[ids], axis=1), ids


class BatchTracker:
    """One depth map, separate mesh renders, one network call per tracking frame."""
    def __init__(self, models):
        self.models = models
        self.refiner = next(iter(models.est.values())).refiner
        cfg = self.refiner.cfg
        if (cfg.trans_rep != 'tracknet' or cfg.rot_rep != 'axis_angle'
                or not cfg.normalize_xyz or cfg.use_normal):
            raise ValueError('Unsupported FoundationPose refiner configuration')
        self.K = torch.as_tensor(models.K, device='cuda', dtype=torch.float32)
        self.offset = {n: fp.get_tf_to_centered_mesh() for n, fp in models.est.items()}
        models.tree = {n: CudaNearest(tree) for n, tree in models.tree.items()}

    @torch.inference_mode()
    def __call__(self, names, rgb, depth):
        from estimater import erode_depth, bilateral_filter_depth, depth2xyzmap_batch
        from learning.training.predict_pose_refine import (
            make_crop_data_batch, egocentric_delta_pose_to_pose, so3_exp_map)

        m, ref = self.models, self.refiner
        cfg = ref.cfg
        image = torch.as_tensor(rgb, device='cuda', dtype=torch.float32)
        z = torch.as_tensor(depth, device='cuda', dtype=torch.float32)
        z = bilateral_filter_depth(erode_depth(z, radius=2, device='cuda'),
                                   radius=2, device='cuda')
        xyz = depth2xyzmap_batch(z[None], self.K[None], zfar=np.inf)[0]
        crops = []
        for name in names:
            fp = m.est[name]
            crops.append(make_crop_data_batch(
                cfg.input_resize, fp.pose_last.reshape(1, 4, 4), fp.mesh, image, z, m.K,
                crop_ratio=cfg.crop_ratio, xyz_map=xyz, cfg=cfg, glctx=fp.glctx,
                mesh_tensors=fp.mesh_tensors, dataset=ref.dataset, mesh_diameter=fp.diameter))

        def stack(field):
            return torch.cat([getattr(c, field) for c in crops])

        rendered = torch.cat((stack('rgbAs'), stack('xyz_mapAs')), dim=1).float()
        observed = torch.cat((stack('rgbBs'), stack('xyz_mapBs')), dim=1).float()
        with torch.autocast('cuda', enabled=ref.amp):
            output = ref.model(rendered, observed)
        # Decode the pinned normalized TrackNet / axis-angle head per mesh.
        delta = output['trans'].float() * (stack('mesh_diameters').reshape(-1, 1)/2)
        rot = so3_exp_map(torch.tanh(output['rot'].float())*cfg.rot_normalizer)
        poses = egocentric_delta_pose_to_pose(
            stack('poseA'), trans_delta=delta, rot_mat_delta=rot.transpose(1, 2))
        camera = (poses @ torch.stack([self.offset[n] for n in names])).cpu().numpy()
        for i, name in enumerate(names):
            m.est[name].pose_last = poses[i:i+1]
        return dict(zip(names, camera))
