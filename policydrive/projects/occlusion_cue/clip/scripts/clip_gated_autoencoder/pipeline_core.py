"""Core CLIP-similarity and residual keypoint reconstruction components.

The executable scripts in this directory only handle datasets, checkpoints,
and CLI arguments.  The model path itself is intentionally kept here:

    CLIP image/text features
      -> cosine similarity (12 occlusion prompts + no-occlusion prompt)
      -> calibrated occlusion probability
      -> gated residual keypoint reconstruction
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


KEYPOINT_NAMES: List[str] = [
    "Rooftop-Front-Left",
    "Rooftop-Front-Right",
    "Rooftop-Rear-Left",
    "Rooftop-Rear-Right",
    "Light-Front-Left",
    "Light-Front-Right",
    "Light-Rear-Left",
    "Light-Rear-Right",
    "Wheel-Front-Left",
    "Wheel-Front-Right",
    "Wheel-Rear-Left",
    "Wheel-Rear-Right",
]

CLIP_SCORE_LABEL_NAMES: List[str] = [
    *(f"{name} occlusion" for name in KEYPOINT_NAMES),
    "No occlusion",
]

EDGE_INDEX_PAIRS = [
    (0, 1), (0, 2), (1, 3), (2, 3),
    (4, 5), (4, 6), (5, 7), (6, 7),
    (8, 9), (8, 10), (9, 11), (10, 11),
    (0, 4), (1, 5), (2, 6), (3, 7),
    (4, 8), (5, 9), (6, 10), (7, 11),
]

LEFT_INDICES = [0, 2, 4, 6, 8, 10]
RIGHT_INDICES = [1, 3, 5, 7, 9, 11]
FRONT_INDICES = [0, 1, 4, 5, 8, 9]
REAR_INDICES = [2, 3, 6, 7, 10, 11]


def compute_clip_cosine_similarity(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
) -> torch.Tensor:
    """Return the pairwise cosine similarity matrix ``[images, prompts]``."""
    if image_features.ndim != 2 or text_features.ndim != 2:
        raise ValueError("CLIP image and text features must both be rank-2 tensors.")
    if image_features.shape[-1] != text_features.shape[-1]:
        raise ValueError(
            "CLIP feature dimensions do not match: "
            f"image={image_features.shape[-1]} text={text_features.shape[-1]}."
        )
    if text_features.dtype != image_features.dtype:
        text_features = text_features.to(dtype=image_features.dtype)
    text_features = text_features.to(device=image_features.device)
    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)
    return image_features @ text_features.transpose(0, 1)


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.act(self.norm(self.linear(x))))


class MLPStack(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: Sequence[int], out_dim: int, dropout: float) -> None:
        super().__init__()
        layers = []
        previous_dim = in_dim
        for hidden_dim in hidden_dims:
            layers.append(MLPBlock(previous_dim, hidden_dim, dropout))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, out_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ClipGatedVehicleKeypointAutoEncoder(nn.Module):
    """CLIP-similarity-conditioned residual keypoint reconstructor.

    The final prediction is ``input + gate_xy * residual``.  Keeping the
    historical class name preserves the training/restore CLI and checkpoint
    metadata used by the existing pipeline.
    """

    def __init__(
        self,
        num_keypoints: int = 12,
        keypoint_hidden_dims: Sequence[int] = (128, 64),
        keypoint_latent_dim: int = 16,
        clip_hidden_dims: Sequence[int] = (32, 32),
        clip_latent_dim: int = 16,
        fusion_hidden_dims: Sequence[int] = (64,),
        dropout: float = 0.1,
        min_gate: float = 0.05,
        clip_bias: Optional[Sequence[float]] = None,
        clip_temperature: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.input_dim = self.num_keypoints * 2
        self.clip_raw_dim = self.num_keypoints + 1
        self.clip_prob_dim = self.num_keypoints
        self.clip_input_dim = self.clip_raw_dim + self.clip_prob_dim
        self.min_gate = float(min_gate)

        bias = torch.as_tensor(
            clip_bias if clip_bias is not None else [0.0] * self.num_keypoints,
            dtype=torch.float32,
        )
        temperature = torch.as_tensor(
            clip_temperature if clip_temperature is not None else [1.0] * self.num_keypoints,
            dtype=torch.float32,
        )
        expected_shape = (self.num_keypoints,)
        if tuple(bias.shape) != expected_shape:
            raise ValueError(f"clip_bias must have length {self.num_keypoints}.")
        if tuple(temperature.shape) != expected_shape:
            raise ValueError(f"clip_temperature must have length {self.num_keypoints}.")
        if torch.any(temperature <= 0):
            raise ValueError("clip_temperature values must be positive.")

        self.register_buffer("clip_bias", bias, persistent=True)
        self.register_buffer("clip_temperature", temperature, persistent=True)

        self.keypoint_encoder = MLPStack(self.input_dim, keypoint_hidden_dims, keypoint_latent_dim, dropout)
        self.clip_encoder = MLPStack(self.clip_input_dim, clip_hidden_dims, clip_latent_dim, dropout)

        fusion_in_dim = keypoint_latent_dim + clip_latent_dim
        fusion_out_dim = fusion_hidden_dims[-1] if fusion_hidden_dims else fusion_in_dim
        self.fusion = (
            MLPStack(fusion_in_dim, fusion_hidden_dims[:-1], fusion_out_dim, dropout)
            if fusion_hidden_dims
            else nn.Identity()
        )
        self.delta_head = MLPStack(fusion_out_dim, (), self.input_dim, dropout)
        self.gate_head = MLPStack(
            fusion_out_dim + self.clip_prob_dim,
            (),
            self.num_keypoints,
            dropout,
        )

    def calibrate_clip(self, clip_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if clip_raw.ndim != 2 or clip_raw.shape[-1] != self.clip_raw_dim:
            raise ValueError(
                f"clip_raw must have shape [batch, {self.clip_raw_dim}], "
                f"got {tuple(clip_raw.shape)}."
            )
        occlusion_similarity = clip_raw[:, : self.num_keypoints]
        no_occlusion_similarity = clip_raw[:, self.num_keypoints : self.num_keypoints + 1]
        clip_logits = (occlusion_similarity - no_occlusion_similarity - self.clip_bias) / self.clip_temperature
        return clip_logits, torch.sigmoid(clip_logits)

    def forward(self, keypoints_norm: torch.Tensor, clip_raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        if keypoints_norm.ndim != 2 or keypoints_norm.shape[-1] != self.input_dim:
            raise ValueError(
                f"keypoints_norm must have shape [batch, {self.input_dim}], "
                f"got {tuple(keypoints_norm.shape)}."
            )
        clip_logits, clip_probs = self.calibrate_clip(clip_raw)
        clip_input = torch.cat([clip_raw, clip_probs], dim=-1)

        keypoint_latent = self.keypoint_encoder(keypoints_norm)
        clip_latent = self.clip_encoder(clip_input)
        fused = self.fusion(torch.cat([keypoint_latent, clip_latent], dim=-1))

        residual = self.delta_head(fused)
        learned_gate = torch.sigmoid(self.gate_head(torch.cat([fused, clip_probs], dim=-1)))
        gate = self.min_gate + (1.0 - self.min_gate) * clip_probs * learned_gate
        gate_xy = gate.repeat_interleave(2, dim=-1)
        prediction = keypoints_norm + gate_xy * residual

        return {
            "prediction": prediction,
            "proposal": keypoints_norm + residual,
            "delta": residual,
            "gate": gate,
            "gate_xy": gate_xy,
            "learned_gate": learned_gate,
            "clip_logits": clip_logits,
            "clip_probs": clip_probs,
        }


ResidualKeypointReconstructor = ClipGatedVehicleKeypointAutoEncoder
