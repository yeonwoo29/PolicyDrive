"""CLIP-similarity-based residual vehicle-keypoint reconstruction."""

from .pipeline_core import (
    CLIP_SCORE_LABEL_NAMES,
    KEYPOINT_NAMES,
    ClipGatedVehicleKeypointAutoEncoder,
    ResidualKeypointReconstructor,
    compute_clip_cosine_similarity,
)

__all__ = [
    "CLIP_SCORE_LABEL_NAMES",
    "KEYPOINT_NAMES",
    "ClipGatedVehicleKeypointAutoEncoder",
    "ResidualKeypointReconstructor",
    "compute_clip_cosine_similarity",
]

