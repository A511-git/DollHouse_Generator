from typing import Any, List, Optional, Tuple, Union
import numpy as np

try:
    import torch
except ImportError:
    torch = None


def matrix_to_quaternion(matrix: "torch.Tensor") -> "torch.Tensor":
    """
    Convert 3x3 rotation matrices to unit quaternions [qw, qx, qy, qz].
    Vectorized on GPU using Shepperd's algorithm. Numerically stable across all SO(3) rotations.
    """
    m00 = matrix[..., 0, 0]
    m01 = matrix[..., 0, 1]
    m02 = matrix[..., 0, 2]
    m10 = matrix[..., 1, 0]
    m11 = matrix[..., 1, 1]
    m12 = matrix[..., 1, 2]
    m20 = matrix[..., 2, 0]
    m21 = matrix[..., 2, 1]
    m22 = matrix[..., 2, 2]

    trace = m00 + m11 + m22

    t0 = 1.0 + trace
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22

    q0_w = 0.5 * torch.sqrt(torch.clamp(t0, min=1e-8))
    q0_x = (m21 - m12) / (4.0 * q0_w)
    q0_y = (m02 - m20) / (4.0 * q0_w)
    q0_z = (m10 - m01) / (4.0 * q0_w)
    q0 = torch.stack([q0_w, q0_x, q0_y, q0_z], dim=-1)

    q1_x = 0.5 * torch.sqrt(torch.clamp(t1, min=1e-8))
    q1_w = (m21 - m12) / (4.0 * q1_x)
    q1_y = (m01 + m10) / (4.0 * q1_x)
    q1_z = (m02 + m20) / (4.0 * q1_x)
    q1 = torch.stack([q1_w, q1_x, q1_y, q1_z], dim=-1)

    q2_y = 0.5 * torch.sqrt(torch.clamp(t2, min=1e-8))
    q2_w = (m02 - m20) / (4.0 * q2_y)
    q2_x = (m01 + m10) / (4.0 * q2_y)
    q2_z = (m12 + m21) / (4.0 * q2_y)
    q2 = torch.stack([q2_w, q2_x, q2_y, q2_z], dim=-1)

    q3_z = 0.5 * torch.sqrt(torch.clamp(t3, min=1e-8))
    q3_w = (m10 - m01) / (4.0 * q3_z)
    q3_x = (m02 + m20) / (4.0 * q3_z)
    q3_y = (m12 + m21) / (4.0 * q3_z)
    q3 = torch.stack([q3_w, q3_x, q3_y, q3_z], dim=-1)

    t_stack = torch.stack([t0, t1, t2, t3], dim=-1)
    max_idx = torch.argmax(t_stack, dim=-1, keepdim=True)
    q_stack = torch.stack([q0, q1, q2, q3], dim=-2)

    quat = torch.gather(q_stack, -2, max_idx.unsqueeze(-1).expand(*max_idx.shape[:-1], 1, 4)).squeeze(-2)
    quat = quat / torch.clamp(torch.norm(quat, dim=-1, keepdim=True), min=1e-8)
    return quat


def build_gaussian_splats_from_moge(
    depth_maps: List[np.ndarray],
    rgb_images: List[np.ndarray],
    extrinsics: np.ndarray,          # (S, 3, 4) [R | t]
    stride: int = 2,
    global_scale: float = 1.2,
    disc_thickness: float = 0.2,
    min_depth: float = 0.1,
    max_depth: float = 20.0,
    mask_ceiling_ratio: float = 0.40,
    device: Optional[str] = None,
) -> Tuple[Any, Any, Any, Any]:
    """
    GPU/CPU conversion of full equirectangular depth maps + RGB into
    world-space 3D Gaussian Splats.
    """
    if torch is None:
        raise ImportError("PyTorch is required for 3D Gaussian Splatting generation.")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    all_pts, all_rgb, all_scales, all_quats = [], [], [], []
    num_views = len(depth_maps)

    for i in range(num_views):
        d_np = depth_maps[i]
        rgb_np = rgb_images[i]

        if stride > 1:
            d_np = d_np[::stride, ::stride]
            rgb_np = rgb_np[::stride, ::stride]

        H, W = d_np.shape[:2]
        d_t = torch.from_numpy(d_np).to(device=device, dtype=torch.float32)
        rgb_t = torch.from_numpy(rgb_np).to(device=device, dtype=torch.float32)

        px = (torch.arange(W, dtype=torch.float32, device=device) + 0.5) * stride
        py = (torch.arange(H, dtype=torch.float32, device=device) + 0.5) * stride
        py_grid, px_grid = torch.meshgrid(py, px, indexing="ij")

        W_full = W * stride
        H_full = H * stride

        lat = (py_grid / H_full - 0.5) * torch.pi
        long = (px_grid / W_full - 0.5) * (2.0 * torch.pi)

        cos_lat = torch.cos(lat)
        sin_lat = torch.sin(lat)
        cos_long = torch.cos(long)
        sin_long = torch.sin(long)

        dx = cos_lat * sin_long
        dy = sin_lat
        dz = cos_lat * cos_long
        dirs = torch.stack([dx, dy, dz], dim=-1)

        pts_cam = dirs * d_t.unsqueeze(-1)

        t_long = torch.stack([cos_long, torch.zeros_like(long), -sin_long], dim=-1)
        t_lat = torch.stack([-sin_lat * sin_long, cos_lat, -sin_lat * cos_long], dim=-1)

        d_long = (2.0 * torch.pi / W_full) * stride
        d_lat = (torch.pi / H_full) * stride

        s1 = d_t * (cos_lat * d_long) * global_scale
        s2 = d_t * (d_lat * global_scale)
        s3 = disc_thickness * torch.minimum(s1, s2)

        scales = torch.stack([s1, s2, s3], dim=-1)
        log_scales = torch.log(torch.clamp(scales, min=1e-5, max=1e2))

        R = torch.from_numpy(extrinsics[i, :3, :3]).to(device=device, dtype=torch.float32)
        t = torch.from_numpy(extrinsics[i, :3, 3]).to(device=device, dtype=torch.float32)

        pts_world = torch.matmul(pts_cam, R.T) + t

        t_long_w = torch.matmul(t_long, R.T)
        t_lat_w = torch.matmul(t_lat, R.T)
        dirs_w = torch.matmul(dirs, R.T)

        R_splat = torch.stack([t_long_w, t_lat_w, dirs_w], dim=-1)
        quats = matrix_to_quaternion(R_splat)

        valid = torch.isfinite(d_t) & (d_t >= min_depth) & (d_t <= max_depth)
        if mask_ceiling_ratio > 0.0:
            cutoff = int(H * mask_ceiling_ratio)
            valid[:cutoff, :] = False

        all_pts.append(pts_world[valid])
        all_rgb.append(rgb_t[valid])
        all_scales.append(log_scales[valid])
        all_quats.append(quats[valid])

    flat_pts = torch.cat(all_pts, dim=0) if all_pts else torch.empty((0, 3), device=device)
    flat_rgb = torch.cat(all_rgb, dim=0) if all_rgb else torch.empty((0, 3), device=device)
    flat_scales = torch.cat(all_scales, dim=0) if all_scales else torch.empty((0, 3), device=device)
    flat_quats = torch.cat(all_quats, dim=0) if all_quats else torch.empty((0, 4), device=device)

    return flat_pts, flat_rgb, flat_scales, flat_quats
