import os
from pathlib import Path
from typing import Optional, Union

import numpy as np


def write_ply(
    filepath: Union[str, Path],
    points: np.ndarray,
    colors: Optional[np.ndarray] = None,
    normals: Optional[np.ndarray] = None,
    binary: bool = True,
):
    """
    High-performance binary PLY point cloud writer with optional colors and normals.
    
    Args:
        filepath: Destination file path.
        points: (N, 3) float array of 3D point coordinates.
        colors: Optional (N, 3) uint8 or float RGB array (0-255).
        normals: Optional (N, 3) float array of surface normals.
        binary: True for little-endian binary PLY, False for ASCII.
    """
    filepath = Path(filepath)
    num_pts = len(points)
    if num_pts == 0:
        print(f"Warning: No points to write to {filepath}")
        return

    filepath.parent.mkdir(parents=True, exist_ok=True)

    has_colors = colors is not None and len(colors) == num_pts
    has_normals = normals is not None and len(normals) == num_pts

    if has_colors and colors.dtype != np.uint8:
        colors = np.clip(colors, 0, 255).astype(np.uint8)

    header = (
        "ply\n"
        f"format {'binary_little_endian 1.0' if binary else 'ascii 1.0'}\n"
        f"element vertex {num_pts}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
    )
    dtype_spec = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]

    if has_normals:
        header += (
            "property float nx\n"
            "property float ny\n"
            "property float nz\n"
        )
        dtype_spec.extend([("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")])

    if has_colors:
        header += (
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
        )
        dtype_spec.extend([("red", "u1"), ("green", "u1"), ("blue", "u1")])

    header += "end_header\n"

    if binary:
        vertex_data = np.empty(num_pts, dtype=dtype_spec)
        vertex_data["x"] = points[:, 0]
        vertex_data["y"] = points[:, 1]
        vertex_data["z"] = points[:, 2]

        if has_normals:
            vertex_data["nx"] = normals[:, 0]
            vertex_data["ny"] = normals[:, 1]
            vertex_data["nz"] = normals[:, 2]

        if has_colors:
            vertex_data["red"] = colors[:, 0]
            vertex_data["green"] = colors[:, 1]
            vertex_data["blue"] = colors[:, 2]

        with open(filepath, "wb") as f:
            f.write(header.encode("ascii"))
            vertex_data.tofile(f)
    else:
        with open(filepath, "w", encoding="ascii") as f:
            f.write(header)
            for i in range(num_pts):
                line = f"{points[i, 0]:.4f} {points[i, 1]:.4f} {points[i, 2]:.4f}"
                if has_normals:
                    line += f" {normals[i, 0]:.4f} {normals[i, 1]:.4f} {normals[i, 2]:.4f}"
                if has_colors:
                    line += f" {int(colors[i, 0])} {int(colors[i, 1])} {int(colors[i, 2])}"
                f.write(line + "\n")
