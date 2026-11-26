import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

from dollhouse.core.config import DirectPipelineConfig
from dollhouse.core.types import PosedSession
from dollhouse.geometry.calibration import calibrate_depth_to_metric
from dollhouse.geometry.projection import compute_equirectangular_ray_directions
from dollhouse.io.arkit_loader import load_arkit_jobdata
from dollhouse.io.ply_writer import write_ply
from dollhouse.io.splat_writer import save_gaussian_splat_ply
from dollhouse.processing.camera_markers import generate_camera_markers
from dollhouse.processing.downsampling import downsample_and_clean_pointcloud


class DirectMappingPipeline:
    """
    Direct depth-to-3D mapping pipeline.

    Loads ARKit trajectory metadata, calibrates/scales depth maps to metric units,
    unprojects equirectangular depth panels into world coordinates using ARKit poses,
    applies ceiling masking and downsampling/outlier cleaning, and exports PLY / 3DGS
    outputs without door detection, ICP, or surface snapping.
    """

    def __init__(self, config: Optional[DirectPipelineConfig] = None):
        self.config = config or DirectPipelineConfig()

    def run(
        self,
        jobdata_path: Union[str, Path],
        data_dir: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        cfg = self.config
        if output_dir:
            cfg.output_dir = output_dir

        out_path = Path(cfg.output_dir) / cfg.scene_name
        out_path.mkdir(parents=True, exist_ok=True)

        print("=================================================================")
        print(f"       DollHouse Direct Depth-Mapping Engine: '{cfg.scene_name}'")
        print("=================================================================")
        print(f"Data directory:    {data_dir}")
        print(f"Jobdata JSON:      {jobdata_path}")
        print(f"Output directory:  {out_path}")
        print(f"Target World:      {cfg.target_world}")
        print(f"Scale Mode:        {cfg.metric_scale_mode}")
        print(f"Ceiling Removal:   Top {cfg.ceiling.mask_ceiling_ratio * 100:.0f}%")
        print(f"Voxel size:        {cfg.downsample.voxel_size * 100:.1f} cm | Splats: {cfg.splat.export_splat}")

        # 1. Parse ARKit sessions and compute direct magneticHeading poses
        sessions: List[PosedSession] = load_arkit_jobdata(
            jobdata_path=jobdata_path,
            data_dir=data_dir,
            target_world=cfg.target_world,
            anchor_index=cfg.anchor_index,
        )
        num_views = len(sessions)
        print(f"\nSuccessfully loaded {num_views} panorama scan stations:")
        for idx, s in enumerate(sessions):
            print(
                f"  [{idx:02d}] Chain #{s.scan_chain_index} | {s.job_id} | "
                f"Heading: {s.magnetic_heading_deg:.1f}° | Pos: [{s.t[0]:.2f}, {s.t[1]:.2f}, {s.t[2]:.2f}]"
            )

        # 2. Load Depth Maps and RGB Images with Metric Scaling
        print(f"\nLoading and scaling {num_views} native depth maps & panoramas...")
        depth_maps: List[np.ndarray] = []
        rgb_images: List[np.ndarray] = []
        extrinsics = np.zeros((num_views, 3, 4), dtype=np.float32)

        for i, s in enumerate(sessions):
            d_arr = np.load(s.depth_path).astype(np.float32)
            if d_arr.ndim == 3:
                d_arr = d_arr.squeeze(-1)

            scale_factor = 1.0
            if cfg.metric_scale_mode == "floor":
                d_arr, scale_factor = calibrate_depth_to_metric(d_arr, s.height_above_floor)
                print(
                    f"  [{i:02d}] {s.job_id}: Calibrated {scale_factor:.2f}x "
                    f"using height above floor ({s.height_above_floor or 0.0:.2f}m)"
                )
            elif cfg.metric_scale_mode == "manual":
                scale_factor = float(cfg.manual_depth_scale)
                d_arr = d_arr * scale_factor
                print(f"  [{i:02d}] {s.job_id}: Scaled by manual factor {scale_factor:.2f}x")
            else:
                print(f"  [{i:02d}] {s.job_id}: Using raw depth scale (1.00x)")

            s.metric_scale_factor = scale_factor

            bgr = cv2.imread(str(s.image_path))
            if bgr is None:
                raise ValueError(f"Could not read image: {s.image_path}")

            h_d, w_d = d_arr.shape[:2]
            h_rgb, w_rgb = bgr.shape[:2]
            if (h_rgb, w_rgb) != (h_d, w_d):
                bgr = cv2.resize(bgr, (w_d, h_d), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth_maps.append(d_arr)
            rgb_images.append(rgb)
            extrinsics[i, :3, :4] = s.c2w_4x4[:3, :4]

        # 3. Export Camera Poses JSON
        poses_json_path = out_path / f"{cfg.scene_name}_camera_poses.json"
        poses_export = {
            "scene_name": cfg.scene_name,
            "num_cameras": num_views,
            "target_world": cfg.target_world,
            "anchor_index": cfg.anchor_index,
            "cameras": [
                {
                    "index": i,
                    "job_id": s.job_id,
                    "filename": s.image_path.name,
                    "scan_chain_index": s.scan_chain_index,
                    "height_above_floor": s.height_above_floor,
                    "metric_scale_factor": s.metric_scale_factor,
                    "origin_arkit": s.origin_arkit.tolist(),
                    "magnetic_heading_deg": s.magnetic_heading_deg,
                    "world_frame": s.world_frame,
                    "translation": s.t.tolist(),
                    "rotation_matrix": s.R.tolist(),
                    "c2w_4x4": s.c2w_4x4.tolist(),
                }
                for i, s in enumerate(sessions)
            ],
        }
        with open(poses_json_path, "w", encoding="utf-8") as f:
            json.dump(poses_export, f, indent=2)
        print(f"\nSaved camera poses JSON to: {poses_json_path}")

        # 4. Optional 3D Gaussian Splatting Export
        splat_ply_path = None
        num_splats = 0
        if cfg.splat.export_splat:
            try:
                from dollhouse.splatting.gaussian_builder import build_gaussian_splats_from_moge
                from dollhouse.splatting.splat_dedup import deduplicate_splats_spatial

                print(f"\nGenerating 3D Gaussian Splats (stride={cfg.splat.splat_stride})...")
                sp_pts, sp_rgb, sp_sc, sp_qt = build_gaussian_splats_from_moge(
                    depth_maps=depth_maps,
                    rgb_images=rgb_images,
                    extrinsics=extrinsics,
                    stride=cfg.splat.splat_stride,
                    min_depth=cfg.min_depth,
                    max_depth=cfg.max_depth,
                    mask_ceiling_ratio=cfg.ceiling.mask_ceiling_ratio,
                    device=cfg.splat.device,
                )

                if cfg.splat.dedup_splats and len(sp_pts) > 0:
                    n_before = len(sp_pts)
                    sp_pts, sp_rgb, sp_sc, sp_qt = deduplicate_splats_spatial(
                        sp_pts, sp_rgb, sp_sc, sp_qt, voxel_size=cfg.splat.splat_dedup_voxel
                    )
                    print(f"  Splat deduplication: {n_before:,} -> {len(sp_pts):,} splats.")

                splat_ply_path = out_path / f"{cfg.scene_name}_splat.ply"
                save_gaussian_splat_ply(
                    filepath=splat_ply_path,
                    points=sp_pts,
                    colors=sp_rgb,
                    scales=sp_sc,
                    quats=sp_qt,
                )
                num_splats = len(sp_pts)
                print(f"Exported {num_splats:,} 3D Gaussian Splats to: {splat_ply_path}")
            except Exception as e:
                print(f"Warning: Failed to generate Gaussian Splats ({e}). Continuing point cloud export.")

        # 5. Direct Multi-View Point Cloud Unprojection
        print("\nUnprojecting full-resolution point cloud with ceiling removal...")
        H, W = depth_maps[0].shape[:2]
        dirs_cam = compute_equirectangular_ray_directions(H, W, stride=1)

        per_view_pts = []
        per_view_rgb = []
        cutoff = int(H * cfg.ceiling.mask_ceiling_ratio) if cfg.ceiling.mask_ceiling_ratio > 0.0 else 0

        for i in range(num_views):
            d_i = depth_maps[i]
            val = np.isfinite(d_i) & (d_i >= cfg.min_depth) & (d_i <= cfg.max_depth)
            if cutoff > 0:
                val[:cutoff, :] = False

            pts_c = dirs_cam * d_i[..., None]
            R_i = extrinsics[i, :3, :3]
            t_i = extrinsics[i, :3, 3]
            pts_w = pts_c @ R_i.T + t_i

            per_view_pts.append(pts_w[val])
            per_view_rgb.append(rgb_images[i][val])

        combined_pts = np.concatenate(per_view_pts, axis=0)
        combined_rgb = np.concatenate(per_view_rgb, axis=0)
        print(f"Assembled {len(combined_pts):,} total raw vertices across {num_views} views.")

        # 6. Voxel Downsampling & Outlier Cleaning
        clean_pts, clean_rgb, normals = downsample_and_clean_pointcloud(
            points=combined_pts,
            colors=combined_rgb,
            voxel_size=cfg.downsample.voxel_size,
            clean_outliers=cfg.downsample.clean_outliers,
            nb_neighbors=cfg.downsample.nb_neighbors,
            std_ratio=cfg.downsample.std_ratio,
            estimate_normals=cfg.downsample.estimate_normals,
        )

        # 7. Camera Visualization Markers
        if cfg.add_camera_viz:
            cam_poses = [s.c2w_4x4 for s in sessions]
            cam_pts, cam_rgb = generate_camera_markers(cam_poses)
            if len(cam_pts) > 0:
                clean_pts = np.concatenate([clean_pts, cam_pts], axis=0)
                clean_rgb = np.concatenate([clean_rgb, cam_rgb], axis=0)
                if normals is not None:
                    dummy_normals = np.zeros_like(cam_pts)
                    normals = np.concatenate([normals, dummy_normals], axis=0)
                print(f"Appended {len(cam_pts):,} camera marker points.")

        # 8. Export Final Point Cloud PLY
        pcd_ply_path = out_path / f"{cfg.scene_name}_pointcloud.ply"
        print(f"Saving final point cloud PLY to: {pcd_ply_path}...")
        write_ply(pcd_ply_path, clean_pts, clean_rgb, normals=normals, binary=True)
        print(f"Successfully exported {len(clean_pts):,} points to: {pcd_ply_path}")

        print("\n=================================================================")
        print("DollHouse Direct Mapping Completed Successfully!")
        print(f"  • Point Cloud PLY:    {pcd_ply_path}")
        if splat_ply_path:
            print(f"  • Gaussian Splat PLY: {splat_ply_path}")
        print(f"  • Camera Poses JSON:  {poses_json_path}")
        print("=================================================================\n")

        return {
            "output_dir": str(out_path),
            "pointcloud_path": str(pcd_ply_path),
            "splat_path": str(splat_ply_path) if splat_ply_path else None,
            "camera_poses_path": str(poses_json_path),
            "num_vertices": len(clean_pts),
            "num_splats": num_splats,
        }
