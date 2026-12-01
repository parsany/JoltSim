from __future__ import annotations

from typing import Any, Tuple

import numpy as np


def has_wgpu() -> bool:
    try:
        import wgpu  # noqa: F401
        return True
    except ImportError:
        return False


def compute_view_matrix(
    eye: Tuple[float, float, float],
    target: Tuple[float, float, float],
    up: Tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Compute a 4x4 column-major look-at view matrix (float32)."""
    e = np.asarray(eye, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    f = t - e
    f = f / max(1e-8, float(np.linalg.norm(f)))
    s = np.cross(f, u)
    s = s / max(1e-8, float(np.linalg.norm(s)))
    u_ortho = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u_ortho
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, e)
    m[1, 3] = -np.dot(u_ortho, e)
    m[2, 3] = np.dot(f, e)
    return m


def compute_projection_matrix(
    fov_deg: float,
    aspect: float,
    near: float = 0.05,
    far: float = 50.0,
) -> np.ndarray:
    """Compute a 4x4 perspective projection matrix (float32)."""
    f = 1.0 / np.tan(np.deg2rad(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(1e-6, aspect)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _shade_hits(
    body_idx: np.ndarray,
    frac: np.ndarray,
    normals: np.ndarray,
    cos_angle: np.ndarray,
    far: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Convert Euclidean ray distance (frac * far) to planar Z-depth along camera forward axis
    depth = (frac * float(far) * cos_angle).astype(np.float32)
    seg = body_idx.astype(np.int32)

    light_dir = np.array([0.4, -0.4, 0.8], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = np.clip(np.sum(normals * light_dir[None, :], axis=-1), 0.15, 1.0)

    rgb = np.empty(body_idx.shape + (3,), dtype=np.uint8)
    rgb[..., 0] = 24
    rgb[..., 1] = 26
    rgb[..., 2] = 32
    hit_mask = seg >= 0
    if np.any(hit_mask):
        ids = seg[hit_mask]
        base_r = ((ids * 67 + 90) % 180 + 60).astype(np.float32)
        base_g = ((ids * 131 + 110) % 180 + 60).astype(np.float32)
        base_b = ((ids * 197 + 140) % 180 + 60).astype(np.float32)
        shade = ndotl[hit_mask]
        rgb[hit_mask, 0] = np.clip(base_r * shade, 0, 255).astype(np.uint8)
        rgb[hit_mask, 1] = np.clip(base_g * shade, 0, 255).astype(np.uint8)
        rgb[hit_mask, 2] = np.clip(base_b * shade, 0, 255).astype(np.uint8)

    return rgb, depth, seg


def get_camera_image(
    world: Any,
    width: int,
    height: int,
    view_matrix: np.ndarray,
    projection_matrix: np.ndarray,
    far: float = 50.0,
    as_torch: bool = False,
    device: str = "cpu",
) -> Tuple[Any, Any, Any]:
    """Render offscreen (rgb uint8, depth float32, seg int32) for World or VecWorld.

    For World: returns shapes (H, W, 3), (H, W), (H, W).
    For VecWorld: returns batched shapes (N, H, W, 3), (N, H, W), (N, H, W).
    When ``as_torch=True``, converts outputs via ``joltsim.to_torch(..., device=device)``.
    """
    view = np.asarray(view_matrix, dtype=np.float32)
    inv_view = np.linalg.inv(view)
    eye = inv_view[:3, 3]
    right = inv_view[:3, 0]
    up = inv_view[:3, 1]
    forward = -inv_view[:3, 2]

    fov_tan_y = 1.0 / max(1e-6, float(projection_matrix[1, 1]))
    fov_tan_x = 1.0 / max(1e-6, float(projection_matrix[0, 0]))

    xs = (2.0 * (np.arange(width, dtype=np.float32) + 0.5) / width - 1.0) * fov_tan_x
    ys = (1.0 - 2.0 * (np.arange(height, dtype=np.float32) + 0.5) / height) * fov_tan_y
    gx, gy = np.meshgrid(xs, ys)

    dirs = (
        gx[..., None] * right[None, None, :]
        + gy[..., None] * up[None, None, :]
        + forward[None, None, :]
    )
    norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs = (dirs / np.maximum(norms, 1e-8)).reshape(-1, 3).astype(np.float32)
    starts = np.broadcast_to(eye[None, :], (width * height, 3)).copy().astype(np.float32)

    is_vec = hasattr(world, "num_envs")
    hits = world.raycast_batch(starts, dirs, float(far))
    cos_hw = np.sum(dirs * forward[None, :], axis=-1).reshape(height, width)

    if is_vec:
        n_envs = int(world.num_envs)
        body_idx = hits["body_idx"].reshape(n_envs, height, width)
        frac = hits["fraction"].reshape(n_envs, height, width)
        normals = np.stack([hits["nx"], hits["ny"], hits["nz"]], axis=-1).reshape(n_envs, height, width, 3)
        cos_angle = np.broadcast_to(cos_hw[None, :, :], (n_envs, height, width))
    else:
        body_idx = hits["body_idx"].reshape(height, width)
        frac = hits["fraction"].reshape(height, width)
        normals = np.stack([hits["nx"], hits["ny"], hits["nz"]], axis=-1).reshape(height, width, 3)
        cos_angle = cos_hw

    rgb, depth, seg = _shade_hits(body_idx, frac, normals, cos_angle, far)

    if as_torch:
        from joltsim.torch_bridge import to_torch

        return (
            to_torch(rgb, device=device, non_blocking=(device != "cpu")),
            to_torch(depth, device=device, non_blocking=(device != "cpu")),
            to_torch(seg, device=device, non_blocking=(device != "cpu")),
        )
    return rgb, depth, seg
