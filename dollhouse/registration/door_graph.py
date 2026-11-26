from typing import Any, Dict, List, Tuple
import numpy as np

from dollhouse.core.types import DetectedDoor


def build_door_connectivity_graph(
    all_doors: List[List[DetectedDoor]],
    world_poses: List[np.ndarray],
    pos_match_m: float = 3.50,
) -> Dict[Tuple[int, int], Tuple[DetectedDoor, DetectedDoor]]:
    """
    Matches door detections across stations to construct an inter-room connectivity graph.
    
    Returns:
        Dict mapping (min_idx, max_idx) -> (door_i, door_j)
    """
    num_views = len(all_doors)
    edges = {}

    for i in range(num_views):
        for j in range(i + 1, num_views):
            best_pair = None
            best_dist = float("inf")

            T_i = world_poses[i]
            T_j = world_poses[j]
            R_i, t_i = T_i[:3, :3], T_i[:3, 3]
            R_j, t_j = T_j[:3, :3], T_j[:3, 3]

            cam_dist = float(np.linalg.norm(t_i - t_j))

            for d_i in all_doors[i]:
                c_cam_i = np.array(d_i.center_3d, dtype=np.float32)
                c_w_i = R_i @ c_cam_i + t_i

                dir_cam_i = np.array([c_cam_i[0], 0.0, c_cam_i[2]], dtype=np.float32)
                norm_i = np.linalg.norm(dir_cam_i)
                if norm_i > 1e-4:
                    dir_cam_i /= norm_i
                dir_w_i = R_i @ dir_cam_i

                for d_j in all_doors[j]:
                    c_cam_j = np.array(d_j.center_3d, dtype=np.float32)
                    c_w_j = R_j @ c_cam_j + t_j

                    dist = float(np.linalg.norm(c_w_i - c_w_j))
                    if dist > pos_match_m:
                        continue

                    dir_cam_j = np.array([c_cam_j[0], 0.0, c_cam_j[2]], dtype=np.float32)
                    norm_j = np.linalg.norm(dir_cam_j)
                    if norm_j > 1e-4:
                        dir_cam_j /= norm_j
                    dir_w_j = R_j @ dir_cam_j

                    dot_dirs = float(np.dot(dir_w_i, dir_w_j))
                    if dot_dirs > 0.35:
                        continue

                    type_penalty = 0.0 if d_i.door_type == d_j.door_type else 2.50
                    width_diff = abs(d_i.width_m - d_j.width_m)
                    score = dist + type_penalty + (2.0 * width_diff) + (1.5 * dot_dirs)
                    if score < best_dist:
                        best_dist = score
                        best_pair = (d_i, d_j)

            if best_pair is not None:
                edges[(i, j)] = best_pair

    return edges
