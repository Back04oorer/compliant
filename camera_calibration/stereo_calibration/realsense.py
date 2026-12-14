"""RealSense D435i RGB only. Never open IR, depth or a second camera as a fallback."""

from contextlib import contextmanager

import numpy as np

SIZE = (640, 480)
FPS = 30


def color_profile(profile, serial, rs):
    device = profile.get_device()
    stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = stream.get_intrinsics()
    name = device.get_info(rs.camera_info.name)
    if device.get_info(rs.camera_info.serial_number) != serial or "D435I" not in name.upper():
        raise ValueError("请选择与序列号对应的 D435i 顶视相机。")
    if (
        (intr.width, intr.height) != SIZE
        or stream.fps() != FPS
        or stream.format() != rs.format.bgr8
    ):
        raise ValueError("实际彩色模式与 640 × 480 BGR8 / 30 FPS 不一致。")
    # An inverse Brown vector is not an OpenCV forward distortion vector. Only the
    # zero-distortion case on our D435i admits the simple pinhole comparison.
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=float)
    if (
        not np.isfinite(K).all()
        or min(intr.fx, intr.fy) <= 0
        or intr.model
        not in (
            rs.distortion.none,
            rs.distortion.brown_conrady,
            rs.distortion.inverse_brown_conrady,
        )
        or len(intr.coeffs) != 5
        or np.any(np.asarray(intr.coeffs) != 0)
    ):
        raise ValueError("该彩色流的出厂模型不支持直接针孔对比，未转换畸变系数。")
    return {
        "name": name,
        "serial": serial,
        "firmware": device.get_info(rs.camera_info.firmware_version),
        "stream": "color",
        "format": "bgr8",
        "fps": FPS,
        "image_size": list(SIZE),
        "K": K.tolist(),
        "distortion": str(intr.model),
        "coeffs": list(intr.coeffs),
    }


@contextmanager
def open_color(serial):
    import pyrealsense2 as rs

    pipe, config = rs.pipeline(), rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, *SIZE, rs.format.bgr8, FPS)
    color_profile(config.resolve(rs.pipeline_wrapper(pipe)), serial, rs)
    profile = pipe.start(config)
    try:
        info = color_profile(profile, serial, rs)

        def read():
            color = pipe.wait_for_frames(3000).get_color_frame()
            if not color:
                raise RuntimeError("未收到彩色帧。请检查 USB 连接。")
            image = np.asanyarray(color.get_data())
            if image.shape != (SIZE[1], SIZE[0], 3) or image.dtype != np.uint8:
                raise ValueError("彩色帧格式发生变化，已停止采集。")
            return color.get_frame_number(), image.copy()

        yield info, read
    finally:
        pipe.stop()
