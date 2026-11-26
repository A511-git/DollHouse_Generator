# DollHouse Generator

A modular 3D scene reconstruction, architectural registration, and dollhouse point cloud / 3D Gaussian Splatting engine.

## Overview
DollHouse Generator takes pre-computed equirectangular RGB panoramas, metric radial depth maps, and ARKit trajectory metadata, and produces clean, aligned 3D models with ceiling clearing and camera trajectories.

## Key Features
- **Clean Subsystem Modularization**: Decoupled modules for `io`, `geometry`, `detection`, `registration`, `processing`, and `splatting`.
- **Pure-Code Door & Portal Detection**: Zero neural network weights. Signal-processing door detection (depth step discontinuity + edge/luminance profiling).
- **Collision-Free Multi-Room Alignment**: Corridor backbone extraction and 1D normal sweeps with navigable free-space veto constraints.
- **Surface Snapping & Deduplication**: KD-tree boundary point blending and spatial voxel deduplication to eliminate double walls.
- **Multi-Format Export**: Binary PLY point clouds (with colors and normals), 3D Gaussian Splat PLY, and camera trajectory JSON.

## Quickstart

### Direct Depth-Mapping Pipeline
Maps equirectangular depth panels and RGB panoramas directly into scaled 3D point clouds and Gaussian Splats using ARKit poses:

```bash
python scripts/run_direct_pipeline.py \
  --jobdata "C:/path/to/jobdata.json" \
  --data_dir "C:/path/to/jobdata_folder" \
  --output "./output" \
  --scene_name "my_dollhouse"
```

## Pipelines & Scripts
- `scripts/run_direct_pipeline.py`: Runs `DirectMappingPipeline` (`dollhouse/pipeline/direct.py`) for direct scaled depth-panel mapping.
- Future feature-mapping / architectural alignment pipelines will live as separate scripts under `scripts/`.
