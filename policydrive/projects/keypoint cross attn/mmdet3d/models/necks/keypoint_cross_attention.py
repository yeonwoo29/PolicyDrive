"""Cross-attention from Perception image queries to reconstructed keypoint tokens."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class KeypointTokenEncoder(nn.Module):
    """Project one detector/keypoint/CLIP token into the attention space."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.layers(tokens)


class KeypointCrossAttention(nn.Module):
    """Fuse keypoint tokens into spatial Perception queries.

    Query
        Per-pixel image/depth feature plus a learned projection of normalized
        image coordinates.
    Key/value
        One token per detected vehicle.  Each token contains bbox geometry,
        reconstructed keypoints, raw CLIP similarity, reconstruction gates,
        detector confidence, and optional temporal features.
    """

    def __init__(
        self,
        query_channels: int,
        token_dim: int,
        embed_dim: int,
        token_hidden_dim: int,
        num_heads: int,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.embed_dim = int(embed_dim)
        self.query_projection = nn.Conv2d(query_channels, embed_dim, kernel_size=1)
        self.position_projection = nn.Conv2d(2, embed_dim, kernel_size=1)
        self.token_encoder = KeypointTokenEncoder(token_dim, token_hidden_dim, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.output_norm = nn.LayerNorm(embed_dim)

    def _position_encoding(self, reference: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = reference.shape
        ys = torch.linspace(0.0, 1.0, height, dtype=reference.dtype, device=reference.device)
        xs = torch.linspace(0.0, 1.0, width, dtype=reference.dtype, device=reference.device)
        ys = ys.view(1, 1, height, 1).expand(batch, 1, height, width)
        xs = xs.view(1, 1, 1, width).expand(batch, 1, height, width)
        return self.position_projection(torch.cat([xs, ys], dim=1))

    def forward(
        self,
        spatial_features: torch.Tensor,
        keypoint_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if spatial_features.ndim != 4:
            raise ValueError("spatial_features must have shape [B, C, H, W].")
        if keypoint_tokens.ndim != 3:
            raise ValueError("keypoint_tokens must have shape [B, T, D].")
        if valid_mask.shape != keypoint_tokens.shape[:2]:
            raise ValueError("valid_mask must have shape [B, T].")

        batch, _, height, width = spatial_features.shape
        valid_mask = valid_mask.to(dtype=torch.bool, device=spatial_features.device)
        keypoint_tokens = keypoint_tokens.to(spatial_features)

        query_map = self.query_projection(spatial_features) + self._position_encoding(spatial_features)
        query = query_map.flatten(2).transpose(1, 2).contiguous()
        key_value = self.token_encoder(keypoint_tokens)

        has_valid_tokens = valid_mask.any(dim=1)
        if (~has_valid_tokens).any():
            # MultiheadAttention cannot consume a row where every key is
            # masked.  Insert a zero sentinel, then zero that sample's output.
            valid_mask = valid_mask.clone()
            key_value = key_value.clone()
            valid_mask[~has_valid_tokens, 0] = True
            key_value[~has_valid_tokens, 0] = 0

        attended, _ = self.attention(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=~valid_mask,
            need_weights=False,
        )
        fused = self.output_norm(query + attended)
        fused_map = fused.transpose(1, 2).reshape(batch, self.embed_dim, height, width).contiguous()
        fused_map = fused_map * has_valid_tokens.to(fused_map).view(batch, 1, 1, 1)
        return fused_map, has_valid_tokens

