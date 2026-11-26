import unittest
import numpy as np

from dollhouse.processing.downsampling import downsample_and_clean_pointcloud
from dollhouse.processing.ceiling import apply_ceiling_mask
from dollhouse.registration.surface_snapping import snap_overlapping_points


class TestProcessing(unittest.TestCase):
    def test_ceiling_mask(self):
        depth = np.ones((100, 200), dtype=np.float32)
        masked = apply_ceiling_mask(depth, mask_ratio=0.40)
        self.assertTrue(np.isnan(masked[:40, :]).all())
        self.assertFalse(np.isnan(masked[40:, :]).any())

    def test_downsample_voxel(self):
        # Create a cluster of points within a small 1cm box
        pts = np.random.uniform(0.0, 0.01, size=(50, 3)).astype(np.float32)
        cols = np.full((50, 3), 200, dtype=np.uint8)
        clean_pts, clean_cols, _ = downsample_and_clean_pointcloud(
            pts, cols, voxel_size=0.05, clean_outliers=False
        )
        # Should reduce to 1 voxel point
        self.assertEqual(len(clean_pts), 1)

    def test_snap_overlapping_points(self):
        # Source point close to target point within snap distance
        src = np.array([[1.0, 1.0, 1.05]], dtype=np.float32)
        tgt = np.array([[1.0, 1.0, 1.00]], dtype=np.float32)
        snapped, count = snap_overlapping_points(src, tgt, max_snap_dist=0.10, blend_weight=0.5)
        self.assertEqual(count, 1)
        # Midpoint should be [1.0, 1.0, 1.025]
        np.testing.assert_allclose(snapped[0], [1.0, 1.0, 1.025], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
