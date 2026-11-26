from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def sequential_chain_registration(
    view_pts_cam: List[np.ndarray],
    view_rgb_cam: List[np.ndarray],
    coarse_world_poses: List[np.ndarray],
    anchor_index: int = 0,
    mode: str = "point_to_plane",
    max_correspondence_distance: float = 0.15,
    min_fitness_threshold: float = 0.15,
    coarse_voxel_size: float = 0.03,
    max_allowed_translation_drift: float = 1.20,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """
    Sequential ICP registration chaining relative to anchor.
    Requires Open3D; if Open3D is not installed, gracefully returns initial coarse poses.
    """
    num_views = len(view_pts_cam)
    refined_poses = [p.copy().astype(np.float32) for p in coarse_world_poses]
    stats = []

    try:
        import open3d as o3d
    except ImportError:
        print("Notice: Open3D not installed; skipping sequential ICP refinement.")
        for i in range(num_views):
            stats.append({
                "view_index": i,
                "status": "SKIPPED_NO_OPEN3D",
                "fitness": 1.0,
                "rmse": 0.0,
                "delta_translation_meters": 0.0,
                "delta_rotation_degrees": 0.0,
            })
        return refined_poses, stats

    pcds_coarse = []
    for idx, pts in enumerate(view_pts_cam):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        if view_rgb_cam is not None and len(view_rgb_cam[idx]) == len(pts):
            pcd.colors = o3d.utility.Vector3dVector(view_rgb_cam[idx].astype(np.float64) / 255.0)
        down = pcd.voxel_down_sample(coarse_voxel_size)
        down.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=coarse_voxel_size * 2.5, max_nn=30))
        pcds_coarse.append(down)

    accumulated_world_pcd = o3d.geometry.PointCloud(pcds_coarse[anchor_index])
    accumulated_world_pcd.transform(refined_poses[anchor_index].astype(np.float64))

    stats.append({
        "view_index": anchor_index,
        "status": "ANCHOR",
        "closest_parent_index": None,
        "fitness": 1.0,
        "rmse": 0.0,
        "delta_translation_meters": 0.0,
        "delta_rotation_degrees": 0.0,
    })

    fixed_indices = [anchor_index]
    unfixed_indices = [i for i in range(num_views) if i != anchor_index]
    step_num = 1

    while len(unfixed_indices) > 0:
        best_u = None
        best_dist = float("inf")
        closest_parent = None

        for u in unfixed_indices:
            pos_u = refined_poses[u][:3, 3]
            for f in fixed_indices:
                pos_f = refined_poses[f][:3, 3]
                dist = float(np.linalg.norm(pos_u - pos_f))
                if dist < best_dist:
                    best_dist = dist
                    best_u = u
                    closest_parent = f

        i = best_u
        pcd_i_cam = pcds_coarse[i]
        T_coarse = refined_poses[i].copy().astype(np.float64)
        pcd_i_world = o3d.geometry.PointCloud(pcd_i_cam).transform(T_coarse)

        res = o3d.pipelines.registration.registration_icp(
            source=pcd_i_world,
            target=accumulated_world_pcd,
            max_correspondence_distance=max_correspondence_distance,
            init=np.eye(4, dtype=np.float64),
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
        )

        T_delta = res.transformation
        fitness = res.fitness
        rmse = res.inlier_rmse
        delta_t = float(np.linalg.norm(T_delta[:3, 3]))
        R_delta = T_delta[:3, :3]
        cos_theta = np.clip((np.trace(R_delta) - 1.0) / 2.0, -1.0, 1.0)
        delta_rot_deg = float(np.degrees(np.arccos(cos_theta)))

        if fitness >= min_fitness_threshold and delta_t <= max_allowed_translation_drift:
            T_refined = (T_delta @ T_coarse).astype(np.float32)
            refined_poses[i] = T_refined

            pcd_aligned = o3d.geometry.PointCloud(pcd_i_cam).transform(T_refined.astype(np.float64))
            accumulated_world_pcd += pcd_aligned
            accumulated_world_pcd = accumulated_world_pcd.voxel_down_sample(coarse_voxel_size)
            accumulated_world_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=coarse_voxel_size * 2.5, max_nn=30))
            status = "CONVERGED"
        else:
            status = f"DRIFT_OR_LOW_OVERLAP ({delta_t*100:.1f}cm)"

        stats.append({
            "view_index": i,
            "step_order": step_num,
            "status": status,
            "closest_parent_index": closest_parent,
            "distance_to_parent_meters": float(best_dist),
            "fitness": float(fitness),
            "rmse": float(rmse),
            "delta_translation_meters": float(delta_t),
            "delta_rotation_degrees": float(delta_rot_deg),
        })

        fixed_indices.append(i)
        unfixed_indices.remove(i)
        step_num += 1

    stats.sort(key=lambda s: s["view_index"])
    return refined_poses, stats
