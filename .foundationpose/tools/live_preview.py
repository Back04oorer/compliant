"""Live RealSense RGB-D and optional mesh-based FoundationPose tracking."""
import argparse
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import pyrealsense2 as rs

from workspace_overlay import TrainingWorkspace
from black_cube import BlackCubeSearch, depth_support

WINDOW = "Brian | FoundationPose RGB-D"
FP_ROOT = Path(__file__).resolve().parents[1]
CUBE_MESH = Path("cube_40mm_R3/cube_40mm_R3_pose_m.obj")
DEFAULT_MESH = FP_ROOT / "models" / CUBE_MESH
if not DEFAULT_MESH.is_file():
    DEFAULT_MESH = FP_ROOT.parent / "sim/assets" / CUBE_MESH


def choose_camera(serial):
    devices = sorted((d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.serial_number))
                     for d in rs.context().query_devices())
    devices.sort(key=lambda pair: "435" not in pair[0])
    if not devices:
        raise RuntimeError("未检测到 RealSense 相机")
    if serial:
        if serial not in dict((s, n) for n, s in devices):
            raise ValueError(f"未检测到相机 {serial}")
        return serial
    for i, (name, sn) in enumerate(devices, 1):
        print(f"{i}. {name}  {sn}")
    choice = input("选择相机 [1]，b 返回：").strip()
    if choice.lower() == "b":
        return None
    index = int(choice or "1")
    if not 1 <= index <= len(devices):
        raise ValueError("相机选项超出范围")
    return devices[index - 1][1]


def polygon_mask(image):
    points = []
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
    title = "Object outline | click vertices, Enter confirm, Esc cancel"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            vis = image.copy()
            if points:
                cv2.polylines(vis, [np.array(points)], len(points) >= 3, (0, 255, 0), 2)
                for xy in points:
                    cv2.circle(vis, xy, 3, (0, 255, 0), -1)
            cv2.imshow(title, vis)
            key = cv2.waitKey(20) & 255
            if key in (13, 10) and len(points) >= 3:
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [np.array(points)], 1)
                return mask.astype(bool)
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.destroyWindow(title)


class Tracker:
    def __init__(self, mesh_path, tmp, *, tracking_iterations=2):
        import trimesh
        import nvdiffrast.torch as dr
        from estimater import FoundationPose
        mesh = trimesh.load(mesh_path, force="mesh")
        if mesh.is_empty:
            raise ValueError("目标网格为空")
        symmetries = None
        if Path(mesh_path).resolve() == DEFAULT_MESH.resolve():
            from scipy.spatial.transform import Rotation
            rotations = Rotation.create_group("O").as_matrix()
            symmetries = np.repeat(np.eye(4)[None], len(rotations), axis=0)
            symmetries[:, :3, :3] = rotations
        self.est = FoundationPose(symmetry_tfs=symmetries, model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                                  mesh=mesh, glctx=dr.RasterizeCudaContext(), debug=0, debug_dir=tmp)
        # A NumPy float64 diameter promotes crop offsets above the camera's float32 precision.
        self.est.diameter = float(self.est.diameter)
        self.bounds = mesh.bounds
        self.tracking_iterations = tracking_iterations

    def estimate_pose(self, bgr, depth, K, mask=None):
        """Return T_camera_object in the color optical frame, in meters."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if mask is not None:
            self.est.pose_last = None
            if np.count_nonzero(mask & (depth > 0)) < 6:
                raise ValueError("目标轮廓内缺少有效深度")
            pose = self.est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=5)
        else:
            pose = self.est.track_one(rgb=rgb, depth=depth, K=K, iteration=self.tracking_iterations)
        if self.est.pose_last is None or not np.isfinite(pose).all() or pose[2, 3] <= 0:
            raise ValueError("未获得有效的目标姿态")
        return pose

    def step(self, bgr, depth, K, mask=None):
        pose = self.estimate_pose(bgr, depth, K, mask)
        self.center_camera = pose[:3, 3].copy()
        return self.draw(bgr, K, pose)

    def draw(self, bgr, K, pose):
        from Utils import draw_posed_3d_box, draw_xyz_axis
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        vis = draw_posed_3d_box(K, img=rgb, ob_in_cam=pose, bbox=self.bounds)
        vis = draw_xyz_axis(vis, ob_in_cam=pose, scale=0.05, K=K, is_input_rgb=True)
        return cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)


def run(serial, mesh, frames):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        registered = False
        reset = False
        count = 0
        tracker = None
        workspace = None
        cube_model = mesh is not None and mesh.resolve() == DEFAULT_MESH.resolve()
        try:
            profile_rgb = profile.get_stream(rs.stream.color).as_video_stream_profile()
            workspace = TrainingWorkspace.from_camera(serial, profile_rgb.intrinsics)
        except (OSError, ValueError, KeyError) as exc:
            print(f"训练区标注不可用：{exc}", flush=True)
        if workspace is not None:
            print("黄色框为右臂 Student 训练时的方块中心摆放区，十字为区域中心。", flush=True)
        automatic = cube_model and workspace is not None
        search = None
        if mesh:
            print("自动查找黄框内的黑块。" if automatic else "按 R 圈选目标并回车确认。", flush=True)
        with tempfile.TemporaryDirectory(prefix="brian-pose-") as tmp:
            while True:
                f = align.process(pipeline.wait_for_frames(5000))
                color, depth_frame = f.get_color_frame(), f.get_depth_frame()
                if not color or not depth_frame:
                    raise RuntimeError("未收到完整 RGB-D 帧")
                bgr = np.asanyarray(color.get_data())
                z = np.asanyarray(depth_frame.get_data()).astype(np.float32) * scale
                intr = color.profile.as_video_stream_profile().intrinsics
                K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float32)
                vis = bgr.copy()
                measured_center = None
                mask = None
                if automatic and not registered:
                    search = search or BlackCubeSearch(workspace, K)
                    mask = search.find(bgr, z)
                elif reset and mesh:
                    selection = bgr.copy()
                    if workspace is not None:
                        workspace.draw(selection)
                    mask = polygon_mask(selection)
                    reset = False
                if mask is not None or registered:
                    tracker = tracker or Tracker(mesh, tmp)
                    try:
                        pose = tracker.estimate_pose(bgr, z, K, mask)
                        if automatic:
                            if mask is None:
                                depth_support(pose, z, K)
                            else:
                                search.verify(pose, mask, z)
                        vis = tracker.draw(bgr, K, pose)
                        measured_center = pose[:3, 3]
                        registered = True
                    except ValueError as exc:
                        print(exc, flush=True)
                        registered = False
                if workspace is not None:
                    workspace.draw(vis, measured_center if cube_model else None)
                depth_vis = cv2.applyColorMap((np.clip(z / 1.5, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                depth_vis[z <= 0] = 0
                center = z[z.shape[0]//2, z.shape[1]//2]
                status = "6D pose" if registered else ("R: select object" if mesh else "RGB-D input")
                if automatic and not registered:
                    status = "Auto: looking for black cube"
                cv2.putText(vis, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,255,0), 2)
                cv2.putText(depth_vis, f"Depth 0-1.5m | center {center:.3f} m", (10,24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
                cv2.imshow(WINDOW, np.hstack((vis, depth_vis)))
                key = cv2.waitKey(1) & 255
                count += 1
                if count == 1:
                    print(f"{serial}: RGB-D {z.shape[1]}x{z.shape[0]}, valid depth={np.count_nonzero(z)}", flush=True)
                if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1 or count == frames:
                    break
                reset = key in (ord("r"), ord("R")) and bool(mesh) and not automatic
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--mesh", type=Path, default=DEFAULT_MESH, help="实物的米制 OBJ/PLY/STL 网格，默认 40 mm R3 方块")
    target.add_argument("--rgbd-only", action="store_true", help="仅预览 RGB-D")
    p.add_argument("--frames", type=int, default=0, help="指定后在若干帧后退出")
    args = p.parse_args()
    serial = choose_camera(args.serial)
    if not serial:
        return
    mesh = None if args.rgbd_only else args.mesh.expanduser()
    if mesh:
        print(f"跟踪模型：{mesh.name}")
    if mesh and not mesh.is_file():
        raise ValueError(f"找不到模型文件 {mesh}")
    print("按 Q/Esc 退出。", flush=True)
    run(serial, mesh, args.frames)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        pass
    except (RuntimeError, ValueError, ImportError, OSError, cv2.error) as exc:
        sys.exit(f"预览失败：{exc}")
