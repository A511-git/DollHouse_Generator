import unittest
import numpy as np

from dollhouse.geometry.coordinates import (
    rotation_matrix_y,
    arkit_to_opencv_rdf_delta,
    closed_form_inverse_se3,
)


class TestCoordinates(unittest.TestCase):
    def test_rotation_matrix_y_identity(self):
        R = rotation_matrix_y(0.0)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-6)

    def test_rotation_matrix_y_90(self):
        R = rotation_matrix_y(90.0)
        expected = np.array([
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ], dtype=np.float32)
        np.testing.assert_allclose(R, expected, atol=1e-5)

    def test_arkit_to_opencv_rdf(self):
        # ARKit: +X East, +Y Up, +Z South
        arkit_delta = np.array([2.0, 1.5, -3.0], dtype=np.float32)
        # RDF: +X East, +Y Down (-Up), +Z North (-South)
        cv_delta = arkit_to_opencv_rdf_delta(arkit_delta)
        expected = np.array([2.0, -1.5, 3.0], dtype=np.float32)
        np.testing.assert_allclose(cv_delta, expected, atol=1e-6)

    def test_closed_form_inverse_se3(self):
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = rotation_matrix_y(45.0)
        T[:3, 3] = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        T_inv = closed_form_inverse_se3(T)
        prod = T @ T_inv
        np.testing.assert_allclose(prod, np.eye(4), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
