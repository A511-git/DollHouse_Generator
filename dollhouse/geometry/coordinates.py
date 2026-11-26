from typing import Optional, Union
import numpy as np

try:
    import torch
except ImportError:
    torch = None


def rotation_matrix_y(angle_deg: float) -> np.ndarray:
    """
    3x3 rotation matrix for yaw rotation around OpenCV RDF vertical (+Y Down) axis.
    Clockwise rotation looking down along +Y (matching clockwise compass heading).
    """
    rad = np.radians(angle_deg)
    cos_a = np.cos(rad)
    sin_a = np.sin(rad)
    return np.array([
        [cos_a, 0.0, sin_a],
        [0.0, 1.0, 0.0],
        [-sin_a, 0.0, cos_a],
    ], dtype=np.float32)


def front_rotation(heading_deg: float) -> np.ndarray:
    """
    Camera-to-world rotation for panorama center in ARKit world:
    Columns are right (+X_cam), down (+Y_cam), forward (+Z_cam).
    """
    theta = np.deg2rad(heading_deg)
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    return np.array([
        [c, 0.0, s],
        [0.0, -1.0, 0.0],
        [s, 0.0, -c]
    ], dtype=np.float32)


def arkit_to_opencv_rdf_delta(delta_arkit: np.ndarray) -> np.ndarray:
    """
    Convert translation vector from ARKit coordinates to OpenCV Cardinal-North world.
    ARKit:       +X East, +Y Up,   +Z South
    OpenCV RDF:  +X East, +Y Down, +Z North
    """
    return np.array([
        delta_arkit[0],   # East -> +X
        -delta_arkit[1],  # Up -> Down (-Y)
        -delta_arkit[2],  # South -> North (+Z)
    ], dtype=np.float32)


def closed_form_inverse_se3(se3: Union[np.ndarray, "torch.Tensor"]) -> Union[np.ndarray, "torch.Tensor"]:
    """
    Computes exact inverse for 4x4 rigid SE(3) transformation matrix:
    T = [ R | t ]
        [ 0 | 1 ]
    T^-1 = [ R^T | -R^T * t ]
           [  0  |     1    ]
    """
    if torch is not None and isinstance(se3, torch.Tensor):
        R = se3[..., :3, :3]
        t = se3[..., :3, 3:]
        R_inv = R.transpose(-2, -1)
        t_inv = -torch.matmul(R_inv, t)
        inv = torch.eye(4, dtype=se3.dtype, device=se3.device).expand_as(se3).clone()
        inv[..., :3, :3] = R_inv
        inv[..., :3, 3:] = t_inv
        return inv
    else:
        se3_np = np.asarray(se3, dtype=np.float32)
        R = se3_np[..., :3, :3]
        t = se3_np[..., :3, 3:]
        R_inv = np.swapaxes(R, -2, -1)
        t_inv = -np.matmul(R_inv, t)
        inv = np.eye(4, dtype=se3_np.dtype)
        if se3_np.ndim > 2:
            inv = np.tile(inv, (*se3_np.shape[:-2], 1, 1))
        inv[..., :3, :3] = R_inv
        inv[..., :3, 3:] = t_inv
        return inv
