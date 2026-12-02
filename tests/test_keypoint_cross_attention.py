from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


NECK_DIR = (
    Path(__file__).resolve().parents[1]
    / "policydrive"
    / "projects"
    / "keypoint cross attn"
    / "mmdet3d"
    / "models"
    / "necks"
)
sys.path.insert(0, str(NECK_DIR))

from keypoint_cross_attention import KeypointCrossAttention  # noqa: E402


class KeypointCrossAttentionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.module = KeypointCrossAttention(
            query_channels=16,
            token_dim=127,
            embed_dim=32,
            token_hidden_dim=24,
            num_heads=4,
        )

    def test_output_shape_and_gradient(self) -> None:
        spatial = torch.randn(2, 16, 5, 7, requires_grad=True)
        tokens = torch.randn(2, 6, 127)
        valid = torch.tensor(
            [[True, True, False, False, False, False], [True, False, False, False, False, False]]
        )
        fused, has_valid = self.module(spatial, tokens, valid)
        self.assertEqual(tuple(fused.shape), (2, 32, 5, 7))
        self.assertTrue(torch.equal(has_valid, torch.tensor([True, True])))
        fused.mean().backward()
        self.assertIsNotNone(spatial.grad)

    def test_no_keypoints_produce_zero_residual_feature(self) -> None:
        spatial = torch.randn(2, 16, 3, 4)
        tokens = torch.randn(2, 5, 127)
        valid = torch.zeros(2, 5, dtype=torch.bool)
        fused, has_valid = self.module(spatial, tokens, valid)
        self.assertFalse(has_valid.any())
        self.assertEqual(torch.count_nonzero(fused).item(), 0)


if __name__ == "__main__":
    unittest.main()
