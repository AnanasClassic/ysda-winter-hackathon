"""Public geometry helpers. Operate on robot geometry and the supplied observation."""
from functools import lru_cache

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from sorbonne.envelope import HIGH, LOW
from sorbonne.model import fk

__all__ = ["ik", "point_cloud"]


def _finite(value, shape, name):
    value = np.asarray(value, dtype=float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return value


def _rotation(value):
    matrix = _finite(value, (3, 3), "rotation")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5) or np.linalg.det(matrix) < 0:
        raise ValueError("Expected a proper 3x3 rotation matrix")
    return matrix


def ik(position, rotation, q_init):
    """Solve a TCP pose in UR Base, in metres and radians, near q_init.

    Returns six joint angles. This is a local pose solver only. It cannot
    certify path feasibility, collision clearance or dynamic constraints.
    """
    goal = _finite(position, (3,), "position")
    orientation = _rotation(rotation)
    seed = _finite(q_init, (6,), "q_init")
    if np.any(seed < LOW) or np.any(seed > HIGH):
        raise ValueError("q_init is outside the Winter joint limits")

    def error(q):
        # The TCP belongs to the tool frame and is independent of finger opening.
        tcp = fk(q, 0)["tcp"][0]
        delta = Rotation.from_matrix(tcp[:3, :3] @ orientation.T).as_rotvec()
        return np.concatenate((tcp[:3, 3] - goal, delta))

    result = least_squares(error, seed, bounds=(LOW, HIGH), max_nfev=48)
    if np.linalg.norm(result.fun) > 1e-5:
        raise ValueError("IK did not converge to this pose from q_init")
    return result.x


@lru_cache(maxsize=4)
def _rays(height, width, stride, intrinsics, distortion):
    # Cache only optical rays. The pose at exposure can change every frame.
    k = np.asarray(intrinsics).reshape(3, 3)
    y = np.arange(0, height, stride, dtype=np.float32)
    x = np.arange(0, width, stride, dtype=np.float32)
    rays = np.ones((len(y), len(x), 3), dtype=np.float32)
    if any(distortion):
        uv = np.empty((len(y), len(x), 2), dtype=np.float32)
        uv[..., 0] = x
        uv[..., 1] = y[:, None]
        xy = cv2.undistortPoints(uv.reshape(-1, 1, 2), k, np.asarray(distortion))
        rays[..., :2] = xy.reshape(uv.shape)
    else:
        rays[..., 0] = (x - k[0, 2]) / k[0, 0]
        rays[..., 1] = (y[:, None] - k[1, 2]) / k[1, 1]
    rays.flags.writeable = False
    return rays


def point_cloud(obs, camera="wrist", *, stride=1, with_rgb=False):
    """Return valid Nx3 XYZ points in UR Base (float32 metres), in row order.

    Set with_rgb=True to also receive matching Nx3 uint8 RGB values. Sampling
    starts at pixel (0, 0) with a step of stride along each image axis.
    """
    if isinstance(stride, (bool, np.bool_)) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    try:
        info = obs["camera_info"][camera]
        depth = np.asarray(obs["depth"][camera])
        rgb = np.asarray(obs["images"][camera])
    except KeyError as exc:
        raise ValueError(f"Missing RGB-D observation for {camera}") from exc
    if depth.ndim != 2 or rgb.shape != depth.shape + (3,) or not info["depth_aligned_to_rgb"]:
        raise ValueError("Expected aligned RGB-D images")
    if not np.issubdtype(depth.dtype, np.floating):
        raise ValueError("Expected metric floating-point depth")
    k = _finite(info["K"], (3, 3), "K")
    d = np.asarray(info["D"], dtype=float).reshape(-1)
    if k[0, 0] <= 0 or k[1, 1] <= 0 or d.size not in (4, 5, 8, 12, 14) or not np.isfinite(d).all():
        raise ValueError("Invalid camera intrinsics")
    pose = _finite(info["T_base_camera"], (4, 4), "T_base_camera")
    _rotation(pose[:3, :3])
    rays = _rays(*depth.shape, int(stride), tuple(k.flat), tuple(d))
    z = depth[::stride, ::stride]
    valid = np.flatnonzero(np.isfinite(z) & (z > 0))
    # Winter stores optical Z. Each cached ray has Z=1.
    points = np.take(rays.reshape(-1, 3), valid, axis=0)
    if valid.size:
        points *= np.take(z, valid)[:, None]
        points = cv2.transform(points[:, None, :], pose[:3].astype(np.float32)).reshape(-1, 3)
    if with_rgb:
        colors = rgb[::stride, ::stride].reshape(-1, 3)
        return points, np.take(colors, valid, axis=0)
    return points
