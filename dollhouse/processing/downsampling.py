from typing import Optional, Tuple
import numpy as np


def downsample_and_clean_pointcloud(
    points: np.ndarray,
    colors: np.ndarray,
    voxel_size: float = 0.02,
    clean_outliers: bool = True,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
    estimate_normals: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Voxel grid downsampling followed by statistical outlier removal (SOR)
    and surface normal estimation.
    Uses Open3D when available; falls back to pure NumPy spatial hashing.
    """
    if len(points) == 0:
        return points, colors, None

    try:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)

        # 1. Voxel Grid Downsampling
        if voxel_size > 0:
            pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

        # 2. Statistical Outlier Removal (SOR)
        if clean_outliers and len(pcd.points) > nb_neighbors:
            pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
            pcd = pcd_clean

        # 3. Normal Estimation
        normals_out = None
        if estimate_normals and len(pcd.points) > 0:
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
            pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))
            normals_out = np.asarray(pcd.normals).astype(np.float32)

        pts_out = np.asarray(pcd.points).astype(np.float32)
        cols_out = (np.asarray(pcd.colors) * 255.0).clip(0, 255).astype(np.uint8)
        return pts_out, cols_out, normals_out

    except ImportError:
        # High-speed pure NumPy spatial hashing fallback
        if voxel_size > 0:
            coords = np.floor(points / voxel_size).astype(np.int64)
            _, unique_idx = np.unique(coords, axis=0, return_index=True)
            pts_out = points[unique_idx]
            cols_out = colors[unique_idx]
            return pts_out, cols_out, None
        return points, colors, None
