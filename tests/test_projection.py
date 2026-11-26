import unittest
import numpy as np

from dollhouse.geometry.projection import (
    compute_equirectangular_ray_directions,
    unproject_depth_to_camera_points,
)


class TestProjection(unittest.TestCase):
    def test_ray_directions_shape_and_norm(self):
        H, W = 64, 128
        dirs = compute_equirectangular_ray_directions(H, W)
        self.assertEqual(dirs.shape, (H, W, 3))
        norms = np.linalg.norm(dirs, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_unproject_depth(self):
        H, W = 32, 64
        depth = np.full((H, W), 2.5, dtype=np.float32)
        pts, dirs = unproject_depth_to_camera_points(depth)
        self.assertEqual(pts.shape, (H, W, 3))
        pts_dists = np.linalg.norm(pts, axis=-1)
        np.testing.assert_allclose(pts_dists, 2.5, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
