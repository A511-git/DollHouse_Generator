import numpy as np


def apply_ceiling_mask(
    depth_map: np.ndarray,
    mask_ratio: float = 0.40,
) -> np.ndarray:
    """
    Masks the top portion of an equirectangular depth map to eliminate ceiling geometry.
    
    Args:
        depth_map: (H, W) radial depth map.
        mask_ratio: Fraction of rows from the top to set to NaN (0.0 to 1.0).
        
    Returns:
        Masked copy of depth_map.
    """
    if mask_ratio <= 0.0:
        return depth_map

    masked = depth_map.copy()
    cutoff = int(masked.shape[0] * min(1.0, max(0.0, mask_ratio)))
    masked[:cutoff, :] = np.nan
    return masked
