from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


CORE_DIR = (
    Path(__file__).resolve().parents[1]
    / "policydrive"
    / "projects"
    / "occlusion_cue"
    / "clip"
    / "scripts"
    / "clip_gated_autoencoder"
)
sys.path.insert(0, str(CORE_DIR))

from pipeline_core import (  # noqa: E402
    ClipGatedVehicleKeypointAutoEncoder,
    compute_clip_cosine_similarity,
)


class ClipKeypointPipelineTest(unittest.TestCase):
    def test_cosine_similarity_normalizes_both_feature_sets(self) -> None:
        image_features = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
        text_features = torch.tensor([[4.0, 0.0], [0.0, 5.0]])
        similarity = compute_clip_cosine_similarity(image_features, text_features)
        self.assertTrue(torch.allclose(similarity, torch.eye(2)))

    def test_prediction_is_gated_residual(self) -> None:
        model = ClipGatedVehicleKeypointAutoEncoder(dropout=0.0).eval()
        keypoints = torch.randn(3, 24)
        clip_raw = torch.randn(3, 13)
        with torch.no_grad():
            output = model(keypoints, clip_raw)
        expected = keypoints + output["gate_xy"] * output["delta"]
        self.assertTrue(torch.allclose(output["prediction"], expected))
        self.assertEqual(tuple(output["gate"].shape), (3, 12))


if __name__ == "__main__":
    unittest.main()
