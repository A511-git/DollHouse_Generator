from typing import Any, Tuple, Union
import numpy as np

try:
    import torch
except ImportError:
    torch = None


def deduplicate_splats_spatial(
    points: Union[np.ndarray, Any],
    colors: Union[np.ndarray, Any],
    scales: Union[np.ndarray, Any],
    quats: Union[np.ndarray, Any],
    voxel_size: float = 0.02,
) -> Tuple[Any, Any, Any, Any]:
    """
    Spatial hash grid deduplication for 3D Gaussian Splats.
    Supports both PyTorch Tensors and NumPy arrays.
    """
    if len(points) == 0:
        return points, colors, scales, quats

    is_torch = False
    if torch is not None and isinstance(points, torch.Tensor):
        is_torch = True
        device = points.device
        pts_np = points.detach().cpu().numpy()
    else:
        pts_np = np.asarray(points)

    voxel_coords = np.floor(pts_np / voxel_size).astype(np.int64)
    keys = (
        (voxel_coords[:, 0] * 73856093)
        ^ (voxel_coords[:, 1] * 19349663)
        ^ (voxel_coords[:, 2] * 83492791)
    )

    _, unique_indices = np.unique(keys, return_index=True)

    if is_torch:
        idx_t = torch.from_numpy(unique_indices).to(device=device, dtype=torch.long)
        return points[idx_t], colors[idx_t], scales[idx_t], quats[idx_t]
    else:
        return points[unique_indices], colors[unique_indices], scales[unique_indices], quats[unique_indices]
