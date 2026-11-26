"""3D Gaussian Splatting generation and deduplication utilities."""
from dollhouse.splatting.gaussian_builder import matrix_to_quaternion, build_gaussian_splats_from_moge
from dollhouse.splatting.splat_dedup import deduplicate_splats_spatial

__all__ = [
    "matrix_to_quaternion",
    "build_gaussian_splats_from_moge",
    "deduplicate_splats_spatial",
]
