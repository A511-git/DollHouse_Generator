import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from dollhouse.core.config import DirectPipelineConfig
from dollhouse.pipeline.direct import DirectMappingPipeline


class TestDirectPipeline(unittest.TestCase):
    def _create_synthetic_dataset(self, root: Path, height_above_floor: float = 1.5):
        data_dir = root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        job_id = "station_001"
        H, W = 32, 64
        # Constant radial depth of 3.0m
        depth = np.full((H, W), 3.0, dtype=np.float32)
        np.save(data_dir / f"{job_id}.npy", depth)

        rgb = np.full((H, W, 3), 180, dtype=np.uint8)
        cv2.imwrite(str(data_dir / f"{job_id}.jpg"), rgb)

        jobdata = [
            {
                "jobId": job_id,
                "magneticHeading": 0.0,
                "scanChain": {"index": 0},
                "arKitData": {"origin": {"x": 0.0, "y": 0.0, "z": 0.0}},
                "arkitCapture": {"sphere": {"heightAboveFloor": height_above_floor}},
            }
        ]
        jobdata_path = root / "jobdata.json"
        with open(jobdata_path, "w", encoding="utf-8") as f:
            json.dump(jobdata, f)

        return jobdata_path, data_dir

    def test_manual_scaling_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobdata_path, data_dir = self._create_synthetic_dataset(root)

            cfg = DirectPipelineConfig(
                scene_name="test_manual",
                output_dir=root / "out",
                metric_scale_mode="manual",
                manual_depth_scale=2.0,
                add_camera_viz=False,
            )
            cfg.downsample.voxel_size = 0.0
            cfg.downsample.clean_outliers = False
            cfg.downsample.estimate_normals = False
            cfg.splat.export_splat = False

            result = DirectMappingPipeline(cfg).run(jobdata_path=jobdata_path, data_dir=data_dir)

            pcd_path = Path(result["pointcloud_path"])
            poses_path = Path(result["camera_poses_path"])
            self.assertTrue(pcd_path.exists())
            self.assertTrue(poses_path.exists())
            self.assertIsNone(result["splat_path"])
            self.assertGreater(result["num_vertices"], 0)

            with open(poses_path, "r", encoding="utf-8") as f:
                poses = json.load(f)
            self.assertEqual(poses["num_cameras"], 1)
            self.assertAlmostEqual(poses["cameras"][0]["metric_scale_factor"], 2.0, places=5)

    def test_floor_scaling_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobdata_path, data_dir = self._create_synthetic_dataset(root, height_above_floor=1.5)

            cfg = DirectPipelineConfig(
                scene_name="test_floor",
                output_dir=root / "out",
                metric_scale_mode="floor",
                add_camera_viz=False,
            )
            cfg.downsample.voxel_size = 0.0
            cfg.downsample.clean_outliers = False
            cfg.downsample.estimate_normals = False
            cfg.splat.export_splat = False

            result = DirectMappingPipeline(cfg).run(jobdata_path=jobdata_path, data_dir=data_dir)
            with open(result["camera_poses_path"], "r", encoding="utf-8") as f:
                poses = json.load(f)

            # Scale factor should be calibrated (> 0, != 1.0 since nadir Y != 1.5 for constant 3.0m depth)
            scale = poses["cameras"][0]["metric_scale_factor"]
            self.assertGreater(scale, 0.2)
            self.assertLess(scale, 1.0)

    def test_cli_script_help_excludes_registration_flags(self):
        repo_root = Path(__file__).resolve().parent.parent
        script_path = repo_root / "scripts" / "run_direct_pipeline.py"
        proc = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        help_text = proc.stdout
        for removed_flag in (
            "--direct",
            "--plain",
            "--no_architecture",
            "--refine_poses",
            "--icp_mode",
            "--no_snap_points",
            "--snap_max_distance",
        ):
            self.assertNotIn(removed_flag, help_text)
        self.assertIn("--metric_scale_mode", help_text)
        self.assertIn("--manual_depth_scale", help_text)


if __name__ == "__main__":
    unittest.main()
