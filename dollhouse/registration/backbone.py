from typing import List, Tuple
import numpy as np

from dollhouse.core.types import PosedSession


def identify_corridor_backbone(
    sessions: List[PosedSession],
    anchor_index: int = 0,
    collinear_cos_thresh: float = 0.50,
) -> Tuple[List[int], List[int]]:
    """
    Identifies continuous corridor backbone using trajectory vectors v_i = orig_{i+1} - orig_i.
    
    Stations with forward collinear displacement (cos(theta) > collinear_cos_thresh) form
    the main corridor spine and are aligned first.
    Stations with sharp turns (> 60 deg) or dead-ends are categorized as branch side-rooms.
    
    Returns:
        backbone_indices, branch_indices
    """
    num_views = len(sessions)
    if num_views <= 2:
        return list(range(num_views)), []

    translations = [s.t for s in sessions]
    backbone = [anchor_index]
    branch = []

    # Sequential walk direction vectors
    walk_vectors = []
    for i in range(num_views - 1):
        v = translations[i + 1] - translations[i]
        norm = np.linalg.norm(v)
        walk_vectors.append(v / norm if norm > 1e-4 else np.array([0.0, 0.0, 1.0], dtype=np.float32))

    for i in range(num_views):
        if i == anchor_index:
            continue

        # Check alignment with predecessor walking vector
        if i > 0 and i < len(walk_vectors):
            cos_sim = float(np.dot(walk_vectors[i - 1], walk_vectors[i]))
            if cos_sim >= collinear_cos_thresh:
                backbone.append(i)
            else:
                branch.append(i)
        else:
            if i not in backbone:
                backbone.append(i)

    return backbone, branch
