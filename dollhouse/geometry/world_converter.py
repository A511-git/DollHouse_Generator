from enum import Enum
from typing import Optional, Tuple, Union
import numpy as np


class CoordinateFrame(str, Enum):
    """Supported 3D coordinate frames for worlds and camera spaces."""
    ARKIT_WORLD = "arkit_world"              # +X East, +Y Up, +Z South (Yaw 0 faces -Z North)
    OPENCV_WORLD = "opencv_world"            # +X East, +Y Down, +Z North
    CANONICAL_ZUP_WORLD = "canonical_zup"    # +X East, +Y North, +Z Up
    OPENCV_RDF_CAM = "opencv_rdf_cam"        # +X Right, +Y Down, +Z Forward
    MOGE_CAM = "moge_cam"                    # +X Backward, +Y Right, +Z Up (Left-handed Z-up)
    OPENGL_RUB_CAM = "opengl_rub_cam"        # +X Right, +Y Up, +Z Backward


class WorldConverter:
    """
    Unified coordinate transformation engine.
    Supports bijective transformations between ARKit, OpenCV, Canonical Z-Up,
    and camera-space representations (OpenCV RDF, MoGe, OpenGL RUB).
    """

    @staticmethod
    def front_rotation(heading_deg: float) -> np.ndarray:
        """
        Camera-to-world rotation for the panorama center (front look direction).
        
        World frame is ARKit: meters, +Y Up, yaw 0 along world -Z (North), clockwise from above.
        Camera frame is OpenCV RDF: columns are right (+X), down (+Y), forward (+Z).
        
        At 0°: forward is world -Z, right is world +X, down is world -Y.
        At 90°: forward is world +X, right is world +Z, down is world -Y.
        """
        theta = np.deg2rad(heading_deg)
        c = float(np.cos(theta))
        s = float(np.sin(theta))
        return np.array([
            [c, 0.0, s],
            [0.0, -1.0, 0.0],
            [s, 0.0, -c]
        ], dtype=np.float32)

    # ----------------- World <-> World Transformations -----------------

    @classmethod
    def get_world_to_world_matrix(
        cls, from_world: CoordinateFrame, to_world: CoordinateFrame
    ) -> np.ndarray:
        """
        Returns the 4x4 rigid transformation matrix M such that:
        P_to = (M[:3, :3] @ P_from.T).T + M[:3, 3]
        """
        if from_world == to_world:
            return np.eye(4, dtype=np.float32)

        # Base transformations to/from ARKit World:
        # ARKit (+X East, +Y Up,   +Z South)
        # OpenCV (+X East, +Y Down, +Z North)
        # Canonical (+X East, +Y North, +Z Up)
        
        # ARKit -> OpenCV: X'=X, Y'=-Y, Z'=-Z
        M_arkit_to_opencv = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)

        # ARKit -> Canonical Z-Up: X'=X, Y'=-Z, Z'=Y
        M_arkit_to_canonical = np.array([
            [1.0,  0.0,  0.0, 0.0],
            [0.0,  0.0, -1.0, 0.0],
            [0.0,  1.0,  0.0, 0.0],
            [0.0,  0.0,  0.0, 1.0],
        ], dtype=np.float32)

        # Map any frame to ARKit first:
        if from_world == CoordinateFrame.ARKIT_WORLD:
            M_from_to_arkit = np.eye(4, dtype=np.float32)
        elif from_world == CoordinateFrame.OPENCV_WORLD:
            M_from_to_arkit = np.linalg.inv(M_arkit_to_opencv)
        elif from_world == CoordinateFrame.CANONICAL_ZUP_WORLD:
            M_from_to_arkit = np.linalg.inv(M_arkit_to_canonical)
        else:
            raise ValueError(f"Unsupported world frame: {from_world}")

        # Map from ARKit to destination:
        if to_world == CoordinateFrame.ARKIT_WORLD:
            M_arkit_to_dest = np.eye(4, dtype=np.float32)
        elif to_world == CoordinateFrame.OPENCV_WORLD:
            M_arkit_to_dest = M_arkit_to_opencv
        elif to_world == CoordinateFrame.CANONICAL_ZUP_WORLD:
            M_arkit_to_dest = M_arkit_to_canonical
        else:
            raise ValueError(f"Unsupported world frame: {to_world}")

        return M_arkit_to_dest @ M_from_to_arkit

    @classmethod
    def convert_world_points(
        cls, points: np.ndarray, from_world: CoordinateFrame, to_world: CoordinateFrame
    ) -> np.ndarray:
        """Transforms 3D world points from one world frame to another."""
        if from_world == to_world or len(points) == 0:
            return points
        M = cls.get_world_to_world_matrix(from_world, to_world)
        R = M[:3, :3]
        t = M[:3, 3]
        return points @ R.T + t

    @classmethod
    def convert_c2w_pose(
        cls,
        c2w: np.ndarray,
        from_world: CoordinateFrame,
        to_world: CoordinateFrame,
    ) -> np.ndarray:
        """Transforms a 4x4 camera-to-world pose between world coordinate systems."""
        if from_world == to_world:
            return c2w
        M = cls.get_world_to_world_matrix(from_world, to_world)
        return M @ c2w

    # ----------------- Camera <-> Camera Transformations -----------------

    @classmethod
    def moge_to_opencv_rdf_cam(cls, pts_moge: np.ndarray) -> np.ndarray:
        """
        Converts camera-space points from MoGe (+X Back, +Y Right, +Z Up)
        to standard OpenCV RDF (+X Right, +Y Down, +Z Forward).
        
        Mapping:
            X_rdf =  Y_moge (Right)
            Y_rdf = -Z_moge (Down)
            Z_rdf = -X_moge (Forward)
        """
        R_moge_to_rdf = np.array([
            [ 0.0,  1.0,  0.0],
            [ 0.0,  0.0, -1.0],
            [-1.0,  0.0,  0.0],
        ], dtype=np.float32)
        return pts_moge @ R_moge_to_rdf.T

    @classmethod
    def opencv_rdf_to_moge_cam(cls, pts_rdf: np.ndarray) -> np.ndarray:
        """
        Converts camera-space points from OpenCV RDF (+X Right, +Y Down, +Z Forward)
        to MoGe (+X Back, +Y Right, +Z Up).
        
        Mapping:
            X_moge = -Z_rdf (Back)
            Y_moge =  X_rdf (Right)
            Z_moge = -Y_rdf (Up)
        """
        R_rdf_to_moge = np.array([
            [ 0.0,  0.0, -1.0],
            [ 1.0,  0.0,  0.0],
            [ 0.0, -1.0,  0.0],
        ], dtype=np.float32)
        return pts_rdf @ R_rdf_to_moge.T
