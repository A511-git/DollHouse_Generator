from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree

from dollhouse.core.types import DetectedDoor
from dollhouse.geometry.coordinates import rotation_matrix_y


def point_to_segment_distance_sq(pts: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Computes squared Euclidean distance from an array of 3D points to line segment (p1 -> p2)."""
    v = p2 - p1
    v_norm_sq = float(np.dot(v, v))
    if v_norm_sq < 1e-6:
        d = pts - p1
        return np.sum(d * d, axis=1)
    t = np.dot(pts - p1, v) / v_norm_sq
    t = np.clip(t, 0.0, 1.0)
    proj = p1 + t[:, None] * v
    diff = pts - proj
    return np.sum(diff * diff, axis=1)


def sweep_1d_door_normal(
    pts_child_cam: np.ndarray,
    child_c2w_init: np.ndarray,
    door_child: DetectedDoor,
    ref_pts_world: np.ndarray,
    navigable_cam_centers: List[np.ndarray],
    navigable_path_segments: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    door_parent_w_pos: Optional[np.ndarray] = None,
    free_space_radius: float = 0.70,
    search_radius_m: float = 2.0,
    step_m: float = 0.08,
    inlier_thresh_m: float = 0.20,
    yaw_range_deg: float = 6.0,
    yaw_step_deg: float = 2.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    1D sweep along the door-normal direction from the ARKit prior center position.
    Strictly penalizes penetration into navigable walkways/camera spheres while
    maximizing portal boundary inliers against ref_pts_world.
    """
    R_init = child_c2w_init[:3, :3].astype(np.float32)
    t_prior = child_c2w_init[:3, 3].astype(np.float32)

    cx, cy, cz = door_child.center_3d
    c_cam_child = np.array([cx, cy, cz], dtype=np.float32)
    c_w_child_prior = R_init @ c_cam_child + t_prior

    v_cam = np.array([cx, 0.0, cz], dtype=np.float32)
    v_norm = float(np.linalg.norm(v_cam))
    if v_norm > 1e-4:
        n_cam = v_cam / v_norm
    else:
        phi_rad = np.radians(door_child.azimuth_deg)
        n_cam = np.array([np.sin(phi_rad), 0.0, np.cos(phi_rad)], dtype=np.float32)

    n_world = R_init @ n_cam
    n_world[1] = 0.0
    n_norm = float(np.linalg.norm(n_world))
    if n_norm > 1e-4:
        n_world /= n_norm
    else:
        n_world = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    stride_eval = max(1, len(pts_child_cam) // 3000)
    pts_sub = pts_child_cam[::stride_eval].astype(np.float32)

    tree_ref = cKDTree(ref_pts_world)
    r_cam_sq = free_space_radius * free_space_radius
    r_path_sq = (free_space_radius * 0.75) ** 2

    if door_parent_w_pos is not None:
        v_gap = door_parent_w_pos - c_w_child_prior
        s_0 = float(np.dot(v_gap, n_world))
        s_0 = float(np.clip(s_0, -search_radius_m, search_radius_m))
        s_min = max(-search_radius_m, s_0 - 0.40)
        s_max = min(search_radius_m, s_0 + 0.40)
        offsets_s = np.linspace(s_min, s_max, 25, dtype=np.float32)
    else:
        offsets_s = np.arange(-search_radius_m, search_radius_m + 1e-4, step_m, dtype=np.float32)

    yaw_shifts = np.arange(-yaw_range_deg, yaw_range_deg + 1e-4, yaw_step_deg, dtype=np.float32)

    best_score = -1e9
    best_T = child_c2w_init.copy()
    best_stats = {
        "inliers": 0,
        "shift_s": 0.0,
        "yaw_deg": 0.0,
        "collision_count": 0,
    }

    for yaw in yaw_shifts:
        R_cand = rotation_matrix_y(yaw) @ R_init
        pts_rot = (R_cand @ pts_sub.T).T

        for s in offsets_s:
            t_cand = t_prior + s * n_world
            pts_cand = pts_rot + t_cand

            collision_count = 0
            for c_pos in navigable_cam_centers:
                d_sq = np.sum((pts_cand - c_pos) ** 2, axis=1)
                collision_count += int(np.sum(d_sq < r_cam_sq))

            if navigable_path_segments:
                for p1, p2 in navigable_path_segments:
                    d_path_sq = point_to_segment_distance_sq(pts_cand, p1, p2)
                    collision_count += int(np.sum(d_path_sq < r_path_sq))

            if collision_count > (0.015 * len(pts_cand)):
                continue

            dists, _ = tree_ref.query(pts_cand, distance_upper_bound=inlier_thresh_m)
            inliers = int(np.sum(dists < inlier_thresh_m))

            drift_pen = abs(float(s))
            score = inliers - (35.0 * drift_pen) - (80.0 * collision_count)

            if score > best_score:
                best_score = score
                best_T = np.eye(4, dtype=np.float32)
                best_T[:3, :3] = R_cand
                best_T[:3, 3] = t_cand
                best_stats = {
                    "inliers": inliers,
                    "shift_s": float(s),
                    "yaw_deg": float(yaw),
                    "collision_count": collision_count,
                }

    return best_T, best_stats


def optimize_collision_free_portal_pose(
    pts_cam: np.ndarray,
    init_c2w: np.ndarray,
    ref_pts_w: np.ndarray,
    navigable_cam_centers: List[np.ndarray],
    navigable_path_segments: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    free_space_radius: float = 0.70,
    search_radius_m: float = 1.80,
    search_step_m: float = 0.15,
    yaw_range_deg: float = 8.0,
    yaw_step_deg: float = 4.0,
    inlier_dist_thresh: float = 0.20,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    General grid search optimizer for rooms when specific door normals are unconstrained.
    """
    R_init = init_c2w[:3, :3].astype(np.float32)
    t_init = init_c2w[:3, 3].astype(np.float32)

    tree_ref = cKDTree(ref_pts_w)
    stride_search = max(1, len(pts_cam) // 2500)
    pts_sub = pts_cam[::stride_search].astype(np.float32)

    x_shifts = np.arange(-search_radius_m, search_radius_m + 1e-4, search_step_m, dtype=np.float32)
    z_shifts = np.arange(-search_radius_m, search_radius_m + 1e-4, search_step_m, dtype=np.float32)
    yaw_shifts = np.arange(-yaw_range_deg, yaw_range_deg + 1e-4, yaw_step_deg, dtype=np.float32)

    best_score = -1e9
    best_T = init_c2w.copy()
    best_stats = {
        "inliers": 0,
        "shift": [0.0, 0.0, 0.0],
        "yaw_deg": 0.0,
        "collision_count": 0,
    }

    r_cam_sq = free_space_radius * free_space_radius
    r_path_sq = (free_space_radius * 0.75) ** 2

    for yaw_deg in yaw_shifts:
        R_cand = rotation_matrix_y(yaw_deg) @ R_init
        pts_rot = (R_cand @ pts_sub.T).T

        for dx in x_shifts:
            for dz in z_shifts:
                t_cand = t_init + np.array([dx, 0.0, dz], dtype=np.float32)
                pts_cand = pts_rot + t_cand

                collision_count = 0
                for c_pos in navigable_cam_centers:
                    d_sq = np.sum((pts_cand - c_pos) ** 2, axis=1)
                    collision_count += int(np.sum(d_sq < r_cam_sq))

                if navigable_path_segments:
                    for p1, p2 in navigable_path_segments:
                        d_path_sq = point_to_segment_distance_sq(pts_cand, p1, p2)
                        collision_count += int(np.sum(d_path_sq < r_path_sq))

                if collision_count > (0.015 * len(pts_cand)):
                    continue

                dists, _ = tree_ref.query(pts_cand, distance_upper_bound=inlier_dist_thresh)
                inliers = int(np.sum(dists < inlier_dist_thresh))

                drift_pen = float(np.sqrt(dx * dx + dz * dz))
                score = inliers - (35.0 * drift_pen) - (80.0 * collision_count)

                if score > best_score:
                    best_score = score
                    best_T = np.eye(4, dtype=np.float32)
                    best_T[:3, :3] = R_cand
                    best_T[:3, 3] = t_cand
                    best_stats = {
                        "inliers": inliers,
                        "shift": [float(dx), 0.0, float(dz)],
                        "yaw_deg": float(yaw_deg),
                        "collision_count": collision_count,
                    }

    return best_T, best_stats
