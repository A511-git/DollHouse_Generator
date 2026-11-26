from typing import Optional, Tuple
import numpy as np


def calibrate_depth_to_metric(
    depth_map: np.ndarray,
    height_above_floor: Optional[float],
    nadir_angle_deg: float = 60.0,
) -> Tuple[np.ndarray, float]:
    """
    Calibrate scale-ambiguous equirectangular depth map to metric meters
    using ARKit's ground-plane height above floor.
    
    In equirectangular projection, nadir (lat near +pi/2, looking straight down)
    intersects the floor. The vertical component is Y_cam = depth * sin(lat).
    Aligning median(Y_nadir) to height_above_floor yields the true metric scale.
    """
    if height_above_floor is None or height_above_floor <= 0:
        return depth_map, 1.0

    H, W = depth_map.shape[:2]
    py = np.arange(H, dtype=np.float32) + 0.5
    lat = (py / H - 0.5) * np.pi  # [-pi/2 (zenith), +pi/2 (nadir)]
    sin_lat = np.sin(lat)[:, None]  # (H, 1)

    # Sample floor region directly beneath the camera (lat > nadir_angle_deg)
    nadir_mask = lat > np.radians(nadir_angle_deg)
    Y_nadir = (depth_map * sin_lat)[nadir_mask, :]
    valid = np.isfinite(Y_nadir) & (Y_nadir > 0.05)

    if not np.any(valid):
        return depth_map, 1.0

    floor_dist_cam = float(np.median(Y_nadir[valid]))
    if floor_dist_cam <= 0:
        return depth_map, 1.0

    scale_factor = float(height_above_floor / floor_dist_cam)
    # Safety clamp scale factor between 0.2x and 10.0x
    scale_factor = max(0.2, min(10.0, scale_factor))
    return depth_map * scale_factor, scale_factor
