import unittest
import numpy as np

from dollhouse.detection.portal_detector import detect_open_portals
from dollhouse.detection.door_detector import merge_nearby_doors
from dollhouse.core.types import DetectedDoor


class TestDetection(unittest.TestCase):
    def test_merge_nearby_doors(self):
        d1 = DetectedDoor(
            station_id="s1", door_id=1, door_name="Door1", door_type="OPEN_PORTAL",
            col_range=[10, 20], center_col=15, azimuth_deg=45.0, width_m=1.0, height_m=2.1,
            center_3d=[1.0, 0.0, 1.0], foreground_depth_m=1.5, background_depth_m=3.0, has_lintel=True,
        )
        # Duplicate detection within 5 degrees
        d2 = DetectedDoor(
            station_id="s1", door_id=2, door_name="Door2", door_type="FRAMED_WOOD_DOOR",
            col_range=[11, 21], center_col=16, azimuth_deg=48.0, width_m=0.9, height_m=2.0,
            center_3d=[1.0, 0.0, 1.0], foreground_depth_m=1.5, background_depth_m=None, has_lintel=True,
        )
        merged = merge_nearby_doors([d1, d2], min_angular_sep_deg=10.0)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].door_type, "OPEN_PORTAL")


if __name__ == "__main__":
    unittest.main()
