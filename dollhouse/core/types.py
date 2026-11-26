from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class PosedSession:
    job_id: str
    image_path: Path
    depth_path: Path
    origin_arkit: np.ndarray        # [X_east, Y_up, Z_south]
    magnetic_heading_deg: float     # Magnetic heading in degrees clockwise from North (-Z)
    c2w_4x4: np.ndarray             # 4x4 camera-to-world matrix
    R: np.ndarray                   # 3x3 rotation matrix
    t: np.ndarray                   # 3D translation vector
    world_frame: str = "arkit_world" # Current world coordinate frame of c2w
    height_above_floor: Optional[float] = None
    scan_chain_index: Optional[int] = None
    chain_id: Optional[str] = None
    previous_job_id: Optional[str] = None
    next_job_id: Optional[str] = None
    captured_at: Optional[str] = None
    distance_to_next_meters: Optional[float] = None
    horizontal_distance_to_next_meters: Optional[float] = None
    metric_scale_factor: float = 1.0
    is_anchor: bool = False


@dataclass
class DetectedDoor:
    station_id: str
    door_id: int
    door_name: str
    door_type: str            # 'OPEN_PORTAL' or 'FRAMED_WOOD_DOOR'
    col_range: List[int]
    center_col: int
    azimuth_deg: float
    width_m: float
    height_m: float
    center_3d: List[float]    # [x, y, z] in camera coordinates (OpenCV RDF)
    foreground_depth_m: float
    background_depth_m: Optional[float]
    has_lintel: bool
