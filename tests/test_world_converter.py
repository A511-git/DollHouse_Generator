import unittest
import numpy as np

from dollhouse.geometry.world_converter import CoordinateFrame, WorldConverter


class TestWorldConverter(unittest.TestCase):
    def test_front_rotation_orthonormality(self):
        for angle in [0.0, 45.0, 90.0, 135.0, 180.0, 270.0]:
            R = WorldConverter.front_rotation(angle)
            # Determinant must be +1.0 (proper rotation)
            det = float(np.linalg.det(R))
            self.assertAlmostEqual(det, 1.0, places=5)
            # R @ R^T = I
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-5)

    def test_front_rotation_look_directions(self):
        # In OpenCV RDF camera frame, forward is [0, 0, 1]
        fwd_cam = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # At 0°: forward in ARKit world should be [0, 0, -1] (North)
        R0 = WorldConverter.front_rotation(0.0)
        fwd_w0 = R0 @ fwd_cam
        np.testing.assert_allclose(fwd_w0, [0.0, 0.0, -1.0], atol=1e-5)

        # At 90°: forward in ARKit world should be [1, 0, 0] (East)
        R90 = WorldConverter.front_rotation(90.0)
        fwd_w90 = R90 @ fwd_cam
        np.testing.assert_allclose(fwd_w90, [1.0, 0.0, 0.0], atol=1e-5)

        # At 180°: forward in ARKit world should be [0, 0, 1] (South)
        R180 = WorldConverter.front_rotation(180.0)
        fwd_w180 = R180 @ fwd_cam
        np.testing.assert_allclose(fwd_w180, [0.0, 0.0, 1.0], atol=1e-5)

        # At 270°: forward in ARKit world should be [-1, 0, 0] (West)
        R270 = WorldConverter.front_rotation(270.0)
        fwd_w270 = R270 @ fwd_cam
        np.testing.assert_allclose(fwd_w270, [-1.0, 0.0, 0.0], atol=1e-5)

    def test_world_to_world_roundtrip(self):
        pts_arkit = np.array([
            [1.0, 2.0, 3.0],
            [-4.0, 0.5, 8.0]
        ], dtype=np.float32)

        # ARKit <-> OpenCV
        pts_cv = WorldConverter.convert_world_points(
            pts_arkit, CoordinateFrame.ARKIT_WORLD, CoordinateFrame.OPENCV_WORLD
        )
        pts_arkit_back = WorldConverter.convert_world_points(
            pts_cv, CoordinateFrame.OPENCV_WORLD, CoordinateFrame.ARKIT_WORLD
        )
        np.testing.assert_allclose(pts_arkit_back, pts_arkit, atol=1e-5)

        # ARKit <-> Canonical Z-Up
        pts_can = WorldConverter.convert_world_points(
            pts_arkit, CoordinateFrame.ARKIT_WORLD, CoordinateFrame.CANONICAL_ZUP_WORLD
        )
        pts_arkit_back2 = WorldConverter.convert_world_points(
            pts_can, CoordinateFrame.CANONICAL_ZUP_WORLD, CoordinateFrame.ARKIT_WORLD
        )
        np.testing.assert_allclose(pts_arkit_back2, pts_arkit, atol=1e-5)

    def test_moge_to_opencv_rdf_roundtrip(self):
        # In MoGe: +Z is Up, +X is Back, +Y is Right
        # In OpenCV RDF: +X is Right, +Y is Down, +Z is Forward
        pts_moge = np.array([
            [1.0, 2.0, 3.0],   # Back=1, Right=2, Up=3
            [0.0, 1.0, 0.0]    # Right=1
        ], dtype=np.float32)

        pts_rdf = WorldConverter.moge_to_opencv_rdf_cam(pts_moge)
        # Expected for pt 0: Right=2 (+X), Down=-3 (+Y), Forward=-1 (+Z)
        np.testing.assert_allclose(pts_rdf[0], [2.0, -3.0, -1.0], atol=1e-5)

        # Roundtrip back to MoGe
        pts_moge_back = WorldConverter.opencv_rdf_to_moge_cam(pts_rdf)
        np.testing.assert_allclose(pts_moge_back, pts_moge, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
