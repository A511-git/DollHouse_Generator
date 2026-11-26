#!/usr/bin/env python3
"""
CLI entry point for the Direct Depth-Mapping Pipeline.
Maps pre-computed equirectangular depth maps and RGB panoramas directly into
scaled 3D point clouds and Gaussian Splats using ARKit trajectory metadata.
"""

import argparse
import sys
from pathlib import Path

# Ensure repository root is on sys.path when invoked directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dollhouse.core.config import DirectPipelineConfig
from dollhouse.pipeline.direct import DirectMappingPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DollHouse Direct Depth-Mapping Pipeline: scaled 3D reconstruction from depth panels and ARKit poses."
    )
    parser.add_argument(
        "--jobdata", "-j",
        type=str,
        required=True,
        help="Path to jobdata.json containing ARKit trajectory metadata.",
    )
    parser.add_argument(
        "--data_dir", "-d",
        type=str,
        required=True,
        help="Directory containing companion <jobId>.jpg and <jobId>.npy files.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./output",
        help="Root output directory (default: ./output).",
    )
    parser.add_argument(
        "--scene_name", "-s",
        type=str,
        default="dollhouse_scene",
        help="Scene name for output folder and generated files.",
    )
    parser.add_argument(
        "--target_world",
        type=str,
        default="arkit",
        choices=["arkit", "opencv", "canonical_zup"],
        help="Target world coordinate system ('arkit', 'opencv', or 'canonical_zup'). Default: arkit.",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.02,
        help="Voxel downsampling size in meters (default: 0.02 = 2.0 cm). Set 0 to disable.",
    )
    parser.add_argument(
        "--mask_ceiling_ratio",
        type=float,
        default=0.40,
        help="Fraction of upper rows to mask out as ceiling (default: 0.40 = top 40%% removed). Set 0 to disable.",
    )
    parser.add_argument(
        "--anchor_index",
        type=int,
        default=0,
        help="Reference station index (default: 0).",
    )
    parser.add_argument(
        "--metric_scale_mode",
        type=str,
        default="floor",
        choices=["floor", "manual", "none"],
        help="Metric depth calibration mode ('floor', 'manual', or 'none').",
    )
    parser.add_argument(
        "--manual_depth_scale",
        type=float,
        default=1.0,
        help="Uniform scale multiplier applied when metric_scale_mode is manual.",
    )
    parser.add_argument(
        "--min_depth",
        type=float,
        default=0.1,
        help="Minimum distance cutoff in meters (default: 0.1m).",
    )
    parser.add_argument(
        "--max_depth",
        type=float,
        default=50.0,
        help="Maximum distance cutoff in meters (default: 50.0m).",
    )
    parser.add_argument(
        "--no_outlier_clean",
        action="store_true",
        help="Disable Statistical Outlier Removal (SOR).",
    )
    parser.add_argument(
        "--no_camera_markers",
        action="store_true",
        help="Disable adding 3D camera visualizer markers into point cloud.",
    )
    parser.add_argument(
        "--no_splat",
        action="store_true",
        help="Disable 3D Gaussian Splats export.",
    )
    parser.add_argument(
        "--splat_stride",
        type=int,
        default=2,
        help="Pixel stride for Gaussian Splats (default: 2 for half-res, 1 for full-res).",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    config = DirectPipelineConfig(
        scene_name=args.scene_name,
        output_dir=args.output,
        target_world=args.target_world,
        anchor_index=args.anchor_index,
        metric_scale_mode=args.metric_scale_mode,
        manual_depth_scale=args.manual_depth_scale,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        add_camera_viz=not args.no_camera_markers,
    )
    config.downsample.voxel_size = args.voxel_size
    config.downsample.clean_outliers = not args.no_outlier_clean
    config.ceiling.mask_ceiling_ratio = args.mask_ceiling_ratio
    config.splat.export_splat = not args.no_splat
    config.splat.splat_stride = args.splat_stride

    pipeline = DirectMappingPipeline(config=config)
    pipeline.run(jobdata_path=args.jobdata, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
