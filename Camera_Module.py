import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError as exc:
    raise ImportError(
        "pyrealsense2 未安装，无法使用 RealSense 相机。请先安装对应版本的 pyrealsense2。"
    ) from exc


class DepthCameraModule:
    """
    Minimal mentor-piper compatible RealSense wrapper.

    Public API kept intentionally small:
    - `intrinsics`
    - `get_image() -> (frames_cat, depth_in_meters, color_bgr)`
    - `get_frame() -> (color_rgb, depth_in_meters)`
    - `stop()`
    """

    def __init__(
        self,
        color_width=1280,
        color_height=720,
        depth_width=640,
        depth_height=480,
        fps=30,
        is_decimate=False,
    ):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.depth, depth_width, depth_height, rs.format.z16, fps)
        self.config.enable_stream(rs.stream.color, color_width, color_height, rs.format.bgr8, fps)

        device_serial = self._pick_device_serial()
        self.config.enable_device(device_serial)
        self.profile = self.pipeline.start(self.config)

        self.device = self.profile.get_device()
        depth_sensor = self.device.first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        self.align = rs.align(rs.stream.color)

        self.is_decimate = bool(is_decimate)
        self.decimation_filter = rs.decimation_filter() if self.is_decimate else None
        color_stream_profile = rs.video_stream_profile(self.profile.get_stream(rs.stream.color))
        self.intrinsics = color_stream_profile.get_intrinsics()

    def _pick_device_serial(self):
        context = rs.context()
        devices = context.query_devices()
        if not devices:
            raise RuntimeError("没有检测到 RealSense 设备。")

        for device in devices:
            name = device.get_info(rs.camera_info.name)
            serial = device.get_info(rs.camera_info.serial_number)
            if "platform camera" not in name.lower():
                return serial
        raise RuntimeError("未找到可用的 RealSense 设备。")

    def get_image(self):
        frames = self.pipeline.wait_for_frames(timeout_ms=5000)
        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame:
            return None, None, None

        if self.decimation_filter is not None:
            depth_frame = self.decimation_filter.process(depth_frame)

        depth_raw = np.asanyarray(depth_frame.get_data())
        color_bgr = np.asanyarray(color_frame.get_data())
        depth_m = depth_raw.astype(np.float32) * float(self.depth_scale)

        frames_cat = np.concatenate(
            [color_bgr.astype(np.float32) / 255.0, depth_raw[..., np.newaxis].astype(np.float32)],
            axis=-1,
        )
        return frames_cat, depth_m, color_bgr

    def get_frame(self):
        _, depth_m, color_bgr = self.get_image()
        if color_bgr is None:
            return None, None
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        return color_rgb, depth_m

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.stop()
