"""Conservative table height map from fixed D455 depth, independent of arm pose."""

import cv2 as cv
import numpy as np


class Heights:
    step = 0.010

    def __init__(self, center, axes, half):
        self.axes = axes
        self.origin = center + axes @ [-half[0], -half[1], half[2]]
        self.shape = tuple(np.ceil(2 * half[:2] / self.step - 1e-8).astype(int))
        # A cell is unknown until a measured ray sees through it.
        self.unknown = np.ones((*self.shape, 13), bool)

    def carve(self, depth, K, world_from_depth):
        # Enclose each voxel in a sphere. Require every pixel covering that
        # sphere to see beyond it, including a depth uncertainty allowance.
        indices = np.argwhere(self.unknown)
        world = self.origin + ((indices + 0.5) * self.step) @ self.axes.T
        xyz = (world - world_from_depth[:3, 3]) @ world_from_depth[:3, :3]
        z = xyz[:, 2]
        valid = z > 0.15
        xyz, z, indices = xyz[valid], z[valid], indices[valid]
        if not len(z):
            return
        xy = xyz[:, :2] / z[:, None]
        uv = np.rint(xy * K.diagonal()[:2] + K[:2, 2]).astype(int)
        radius = self.step * np.sqrt(3) / 2 + 0.004
        span = np.ceil(
            0.5 + max(K[0, 0], K[1, 1]) * radius * (1 + abs(xy).max(1)) / (z - radius)
        ).astype(int)
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype("f")
        for r in np.unique(span):
            use = (
                (span == r)
                & (uv[:, 0] >= r)
                & (uv[:, 1] >= r)
                & (uv[:, 0] < depth.shape[1] - r)
                & (uv[:, 1] < depth.shape[0] - r)
            )
            if not use.any():
                continue
            nearest = cv.erode(depth, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
            u, v = uv[use].T
            clear = nearest[v, u] > z[use] + radius + 0.010
            self.unknown[tuple(indices[use][clear].T)] = False

    def finish(self):
        # Unseen cells retain the maximum physical height on this board.
        levels = np.minimum(0.127, self.step * np.arange(1, self.unknown.shape[2] + 1))
        self.top = (self.unknown * levels).max(2) + 0.005

    def depth(self, points):
        p = (points - self.origin) @ self.axes
        lo = np.maximum(0, np.floor((p[:, :2].min(0) - 0.005) / self.step).astype(int))
        hi = np.minimum(
            self.shape, np.ceil((p[:, :2].max(0) + 0.005) / self.step).astype(int)
        )
        if np.any(hi <= lo):
            return 0.0
        return max(0.0, self.top[lo[0] : hi[0], lo[1] : hi[1]].max() - p[:, 2].min())


def capture(grid, cameras):
    """Use each D455's measured RGB mount and its own depth-to-color transform."""
    import pyrealsense2 as rs

    used = set()
    mounts = {cameras[name]["device"]["serial"]: name for name in ("left", "right")}
    for dev in rs.context().query_devices():
        if "D455" not in dev.get_info(rs.camera_info.name):
            continue
        serial = dev.get_info(rs.camera_info.serial_number)
        name = mounts.get(serial)
        if name is None or name in used:
            continue
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, 1280, 800, rs.format.rgb8, 30)
        cfg.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
        pipe = rs.pipeline()
        profile = pipe.start(cfg)
        try:
            color = profile.get_stream(rs.stream.color).as_video_stream_profile()
            depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()

            def matrix(i):
                return np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.0]])

            i = depth.get_intrinsics()
            if np.any(i.coeffs):
                continue
            e = depth.get_extrinsics_to(color)
            T = np.eye(4)
            T[:3, :3] = np.reshape(e.rotation, (3, 3), order="F")
            T[:3, 3] = e.translation
            frames = []
            for _ in range(3):
                f = pipe.wait_for_frames().get_depth_frame()
                frames.append(np.asanyarray(f.get_data()).copy() * f.get_units())
            grid.carve(
                np.min(frames, 0), matrix(i), np.array(cameras[name]["T"]) @ T
            )
            used.add(name)
        finally:
            pipe.stop()
    return sorted(used)
