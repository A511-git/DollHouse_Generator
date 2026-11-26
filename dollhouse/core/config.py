from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union


@dataclass
class DownsampleConfig:
    voxel_size: float = 0.02
    clean_outliers: bool = True
    nb_neighbors: int = 20
    std_ratio: float = 2.0
    estimate_normals: bool = True


@dataclass
class CeilingConfig:
    mask_ceiling_ratio: float = 0.40  # Top fraction to mask out (e.g. 0.40 = 40%)
    reg_ceiling_ratio: float = 0.20   # Maximum cutoff during registration to preserve lintels


@dataclass
class RegistrationConfig:
    enabled: bool = True
    use_door_graph: bool = True
    refine_poses_icp: bool = False
    icp_mode: str = "point_to_plane"  # 'point_to_plane' or 'colored'
    icp_max_distance: float = 0.15
    max_drift: float = 1.20
    free_space_radius: float = 0.70
    search_radius_m: float = 2.0
    snap_points: bool = True
    snap_max_distance: float = 0.12
    blend_weight: float = 0.5


@dataclass
class SplatConfig:
    export_splat: bool = True
    splat_stride: int = 2
    global_scale: float = 1.2
    disc_thickness: float = 0.2
    dedup_splats: bool = True
    splat_dedup_voxel: float = 0.02
    device: Optional[str] = None


@dataclass
class DirectPipelineConfig:
    """Configuration for the direct depth-to-point-cloud mapping pipeline."""

    scene_name: str = "dollhouse_scene"
    output_dir: Union[str, Path] = "./output"
    target_world: str = "arkit"  # 'arkit', 'opencv', 'canonical_zup'
    anchor_index: int = 0
    metric_scale_mode: str = "floor"  # 'floor', 'manual', 'none'
    manual_depth_scale: float = 1.0
    min_depth: float = 0.1
    max_depth: float = 50.0
    add_camera_viz: bool = True

    downsample: DownsampleConfig = field(default_factory=DownsampleConfig)
    ceiling: CeilingConfig = field(default_factory=CeilingConfig)
    splat: SplatConfig = field(default_factory=SplatConfig)


@dataclass
class PipelineConfig:
    scene_name: str = "dollhouse_scene"
    output_dir: Union[str, Path] = "./output"
    target_world: str = "arkit"  # 'arkit', 'opencv', 'canonical_zup'
    anchor_index: int = 0
    metric_scale_mode: str = "floor"  # 'floor', 'manual', 'none'
    manual_depth_scale: float = 1.0
    min_depth: float = 0.1
    max_depth: float = 50.0
    add_camera_viz: bool = True

    downsample: DownsampleConfig = field(default_factory=DownsampleConfig)
    ceiling: CeilingConfig = field(default_factory=CeilingConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    splat: SplatConfig = field(default_factory=SplatConfig)
