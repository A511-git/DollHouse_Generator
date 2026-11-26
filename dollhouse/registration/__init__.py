"""Architectural registration, backbone ordering, portal mating, and ICP refinement."""
from dollhouse.registration.backbone import identify_corridor_backbone
from dollhouse.registration.door_graph import build_door_connectivity_graph
from dollhouse.registration.portal_sweep import sweep_1d_door_normal, optimize_collision_free_portal_pose
from dollhouse.registration.surface_snapping import snap_overlapping_points, deduplicate_pointcloud_voxels
from dollhouse.registration.icp_refiner import sequential_chain_registration

__all__ = [
    "identify_corridor_backbone",
    "build_door_connectivity_graph",
    "sweep_1d_door_normal",
    "optimize_collision_free_portal_pose",
    "snap_overlapping_points",
    "deduplicate_pointcloud_voxels",
    "sequential_chain_registration",
]
