from pathlib import Path
from typing import Optional, Union

import numpy as np

try:
    import torch
except ImportError:
    torch = None


def save_gaussian_splat_ply(
    filepath: Union[str, Path],
    points: Union[np.ndarray, "torch.Tensor"],
    colors: Union[np.ndarray, "torch.Tensor"],
    scales: Union[np.ndarray, "torch.Tensor"],
    quats: Union[np.ndarray, "torch.Tensor"],
    opacities: Optional[Union[np.ndarray, "torch.Tensor"]] = None,
):
    """
    Exports points as standard 3D Gaussian Splatting binary PLY format.
    Compatible with SuperSplat, PlayCanvas, Luma AI, and WebGL 3DGS Viewers.
    
    Format:
        x, y, z (float32)
        nx, ny, nz (float32, 0.0)
        f_dc_0, f_dc_1, f_dc_2 (float32, spherical harmonics DC color)
        opacity (float32)
        scale_0, scale_1, scale_2 (float32, log scale)
        rot_0, rot_1, rot_2, rot_3 (float32, quaternion qw, qx, qy, qz)
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if torch is not None and isinstance(points, torch.Tensor):
        N = points.shape[0]
        if N == 0:
            print(f"Warning: No Gaussians to save for {filepath}")
            return

        device = points.device
        pts = points.to(dtype=torch.float32)
        cols = colors.to(device=device, dtype=torch.float32)
        sh_dc = ((cols / 255.0) - 0.5) / 0.28209479177387814

        normals = torch.zeros((N, 3), dtype=torch.float32, device=device)

        if opacities is None:
            opacities = torch.full((N, 1), 4.5, dtype=torch.float32, device=device)
        else:
            opacities = opacities.to(device=device, dtype=torch.float32)
            if opacities.ndim == 1:
                opacities = opacities.unsqueeze(-1)

        scales = scales.to(device=device, dtype=torch.float32)
        quats = quats.to(device=device, dtype=torch.float32)

        packed = torch.cat([pts, normals, sh_dc, opacities, scales, quats], dim=-1)
        raw_bytes = packed.contiguous().cpu().numpy().tobytes()
    else:
        pts_np = np.asarray(points, dtype=np.float32)
        N = len(pts_np)
        if N == 0:
            print(f"Warning: No Gaussians to save for {filepath}")
            return

        cols_np = np.asarray(colors, dtype=np.float32)
        sh_dc_np = ((cols_np / 255.0) - 0.5) / 0.28209479177387814
        normals_np = np.zeros((N, 3), dtype=np.float32)

        if opacities is None:
            opacities_np = np.full((N, 1), 4.5, dtype=np.float32)
        else:
            opacities_np = np.asarray(opacities, dtype=np.float32)
            if opacities_np.ndim == 1:
                opacities_np = opacities_np[:, None]

        scales_np = np.asarray(scales, dtype=np.float32)
        quats_np = np.asarray(quats, dtype=np.float32)

        packed_np = np.concatenate([pts_np, normals_np, sh_dc_np, opacities_np, scales_np, quats_np], axis=-1)
        raw_bytes = packed_np.astype(np.float32).tobytes()

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {N}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    )

    with open(filepath, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(raw_bytes)
