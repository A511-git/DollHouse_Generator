from typing import Optional, Tuple
import numpy as np


def compute_equirectangular_ray_directions(
    height: int,
    width: int,
    stride: int = 1,
) -> np.ndarray:
    """
    Computes unit ray directions in OpenCV RDF camera coordinates (+X Right, +Y Down, +Z Forward)
    for an equirectangular panorama of size (height, width).
    
    Returns:
        (H_out, W_out, 3) float32 unit direction vectors.
    """
    px = (np.arange(0, width, stride, dtype=np.float32) + 0.5)
    py = (np.arange(0, height, stride, dtype=np.float32) + 0.5)
    px_grid, py_grid = np.meshgrid(px, py)

    lat = (py_grid / height - 0.5) * np.pi          # [-pi/2 (zenith), +pi/2 (nadir)]
    lon = (px_grid / width - 0.5) * (2.0 * np.pi)   # [-pi, +pi]

    cos_lat = np.cos(lat)
    sin_lat = np.sin(lat)
    cos_lon = np.cos(lon)
    sin_lon = np.sin(lon)

    dx = cos_lat * sin_lon
    dy = sin_lat
    dz = cos_lat * cos_lon

    dirs = np.stack([dx, dy, dz], axis=-1).astype(np.float32)
    return dirs


def unproject_depth_to_camera_points(
    depth_map: np.ndarray,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unprojects a radial depth map to 3D camera points and corresponding ray directions.
    """
    H, W = depth_map.shape[:2]
    if stride > 1:
        depth_sub = depth_map[::stride, ::stride]
    else:
        depth_sub = depth_map

    dirs = compute_equirectangular_ray_directions(H, W, stride=stride)
    pts_cam = dirs * depth_sub[..., None]
    return pts_cam, dirs


def unproject_depth_to_world_points(
    depth_map: np.ndarray,
    c2w_4x4: np.ndarray,
    rgb_image: Optional[np.ndarray] = None,
    stride: int = 1,
    min_depth: float = 0.1,
    max_depth: float = 50.0,
    mask_ceiling_ratio: float = 0.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Unprojects equirectangular depth map into world coordinates using 4x4 cam2world matrix.
    Optionally samples corresponding RGB colors and masks upper ceiling rows.
    """
    H, W = depth_map.shape[:2]
    pts_cam, _ = unproject_depth_to_camera_points(depth_map, stride=stride)

    if stride > 1:
        d_sub = depth_map[::stride, ::stride]
        rgb_sub = rgb_image[::stride, ::stride] if rgb_image is not None else None
    else:
        d_sub = depth_map
        rgb_sub = rgb_image

    valid = np.isfinite(d_sub) & (d_sub >= min_depth) & (d_sub <= max_depth)

    if mask_ceiling_ratio > 0.0:
        cutoff = int(d_sub.shape[0] * mask_ceiling_ratio)
        valid[:cutoff, :] = False

    R = c2w_4x4[:3, :3]
    t = c2w_4x4[:3, 3]

    pts_valid = pts_cam[valid]
    pts_world = pts_valid @ R.T + t

    cols_valid = rgb_sub[valid] if rgb_sub is not None else None

    return pts_world, cols_valid
