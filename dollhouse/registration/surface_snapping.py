from typing import Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree


def snap_overlapping_points(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    max_snap_dist: float = 0.12,
    blend_weight: float = 0.5,
) -> Tuple[np.ndarray, int]:
    """
    Directly snaps overlapping points within max_snap_dist towards the reference surface.
    Non-overlapping points remain completely rigid and untwisted.
    
    Args:
        source_pts: (N, 3) moving point cloud coordinates in world space.
        target_pts: (M, 3) reference world point cloud coordinates.
        max_snap_dist: Max distance threshold (e.g. 0.12m = 12cm).
        blend_weight: 0.5 = midpoint average, 1.0 = snap fully to target.
        
    Returns:
        snapped_pts: (N, 3) array with overlapping points snapped.
        num_snapped: count of points that were snapped.
    """
    if len(source_pts) == 0 or len(target_pts) == 0:
        return source_pts, 0

    tree = cKDTree(target_pts)
    dists, idxs = tree.query(source_pts, k=1)
    snapped = source_pts.copy()
    overlap_mask = dists < max_snap_dist
    num_snapped = int(np.sum(overlap_mask))

    if num_snapped > 0:
        snapped[overlap_mask] = (
            (1.0 - blend_weight) * source_pts[overlap_mask]
            + blend_weight * target_pts[idxs[overlap_mask]]
        )

    return snapped, num_snapped


def deduplicate_pointcloud_voxels(
    points: np.ndarray,
    colors: np.ndarray,
    normals: Optional[np.ndarray] = None,
    voxel_size: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Seamless voxel centroid snapping.
    Averages points and RGB falling within each 3D voxel cell,
    collapsing millimeter/centimeter double layers into a crisp single surface.
    """
    if len(points) == 0:
        return points, colors, normals

    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
        if normals is not None:
            pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
        pcd_down = pcd.voxel_down_sample(voxel_size)
        pts_out = np.asarray(pcd_down.points, dtype=np.float32)
        cols_out = (np.asarray(pcd_down.colors) * 255.0).clip(0, 255).astype(np.uint8)
        normals_out = np.asarray(pcd_down.normals, dtype=np.float32) if pcd_down.has_normals() else None
        return pts_out, cols_out, normals_out
    except ImportError:
        # High speed NumPy spatial hashing
        coords = np.floor(points / voxel_size).astype(np.int64)
        _, unique_idx = np.unique(coords, axis=0, return_index=True)
        pts_out = points[unique_idx]
        cols_out = colors[unique_idx]
        normals_out = normals[unique_idx] if normals is not None else None
        return pts_out, cols_out, normals_out
