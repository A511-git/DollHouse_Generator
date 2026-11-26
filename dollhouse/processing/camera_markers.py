from typing import List, Tuple
import numpy as np


def generate_camera_markers(
    poses: List[np.ndarray],
    radius: float = 0.25,
    sphere_radius: float = 0.06,
    num_ring_points: int = 72,
    num_sphere_points: int = 120,
    ray_length: float = 0.40,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synthesizes 3D point cloud camera markers:
    - Spheres at camera centers
    - Horizontal rings around cameras
    - Sight rays pointing forward (+Z)
    """
    palette = [
        (255, 0, 128),   # Pink
        (0, 255, 255),   # Cyan
        (255, 220, 0),   # Gold
        (0, 255, 128),   # Emerald
        (255, 128, 0),   # Orange
        (180, 0, 255),   # Purple
    ]

    marker_pts, marker_rgb = [], []
    phi_golden = np.pi * (np.sqrt(5.0) - 1.0)

    for idx, p in enumerate(poses):
        c = p[:3, 3]
        color = palette[idx % len(palette)]

        # Optical center sphere
        for i in range(num_sphere_points):
            y = 1.0 - (i / float(max(1, num_sphere_points - 1))) * 2.0
            r_y = np.sqrt(max(0.0, 1.0 - y * y))
            theta = phi_golden * i
            x = np.cos(theta) * r_y
            z = np.sin(theta) * r_y
            for s in [0.5, 1.0]:
                marker_pts.append(c + s * sphere_radius * np.array([x, y, z], dtype=np.float32))
                marker_rgb.append(color)

        # Horizontal ground ring
        angles = np.linspace(0, 2 * np.pi, num_ring_points, endpoint=False)
        for a in angles:
            marker_pts.append(c + np.array([radius * np.cos(a), 0.0, radius * np.sin(a)], dtype=np.float32))
            marker_rgb.append(color)

        # Forward sight ray (+Z in OpenCV RDF)
        forward = p[:3, 2]
        for s in np.linspace(sphere_radius, ray_length, 25):
            marker_pts.append(c + s * forward)
            marker_rgb.append((255, 255, 255))

    if not marker_pts:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    return np.array(marker_pts, dtype=np.float32), np.array(marker_rgb, dtype=np.uint8)
