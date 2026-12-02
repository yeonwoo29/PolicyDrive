from __future__ import annotations

from pathlib import Path
from typing import Any

import clip
import torch
import torch.nn as nn

from projects.nusc_occlusion_clip.data.prompt_bank import ALL_LABELS, build_prompt_bank


def load_clip_model(model_name: str, device: torch.device) -> torch.nn.Module:
    model, _ = clip.load(model_name, device=device, jit=False)
    return model


def set_trainable_flags(model: torch.nn.Module, freeze_text: bool, freeze_visual: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True
    if freeze_text:
        for parameter in model.transformer.parameters():
            parameter.requires_grad = False
        model.token_embedding.weight.requires_grad = False
        model.positional_embedding.requires_grad = False
        model.ln_final.weight.requires_grad = False
        model.ln_final.bias.requires_grad = False
        model.text_projection.requires_grad = False
    if freeze_visual:
        for parameter in model.visual.parameters():
            parameter.requires_grad = False


class PromptSimilarityHead(nn.Module):
    def __init__(
        self,
        num_labels: int,
        init_scale: float = 5.0,
        max_scale: float = 20.0,
        trainable_scale: bool = True,
        trainable_bias: bool = True,
    ):
        super().__init__()
        self.max_scale = float(max_scale)
        initial_log_scale = torch.log(torch.tensor(float(init_scale)))
        if trainable_scale:
            self.log_scale = nn.Parameter(initial_log_scale.clone())
        else:
            self.register_buffer("log_scale", initial_log_scale)
        bias = torch.zeros(num_labels, dtype=torch.float32)
        if trainable_bias:
            self.bias = nn.Parameter(bias)
        else:
            self.register_buffer("bias", bias)

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=self.max_scale)

    def forward(self, image_features: torch.Tensor, classifier: torch.Tensor) -> torch.Tensor:
        return self.scale() * (image_features @ classifier.t()) + self.bias


def encode_prompt_bank(
    model: torch.nn.Module,
    device: torch.device,
    label_names: list[str] | None = None,
    num_templates: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    labels = label_names or list(ALL_LABELS)
    bank = build_prompt_bank(num_templates=num_templates)
    positive_embeddings = []
    negative_embeddings = []
    for label in labels:
        pos_tokens = clip.tokenize(bank.positive_prompts_by_label[label], truncate=True).to(device)
        neg_tokens = clip.tokenize(bank.negative_prompts_by_label[label], truncate=True).to(device)
        pos_features = model.encode_text(pos_tokens)
        neg_features = model.encode_text(neg_tokens)
        pos_features = pos_features / pos_features.norm(dim=-1, keepdim=True)
        neg_features = neg_features / neg_features.norm(dim=-1, keepdim=True)
        pos_label = pos_features.mean(dim=0, keepdim=True)
        neg_label = neg_features.mean(dim=0, keepdim=True)
        pos_label = pos_label / pos_label.norm(dim=-1, keepdim=True)
        neg_label = neg_label / neg_label.norm(dim=-1, keepdim=True)
        positive_embeddings.append(pos_label.squeeze(0))
        negative_embeddings.append(neg_label.squeeze(0))
    return torch.stack(positive_embeddings, dim=0), torch.stack(negative_embeddings, dim=0)


def build_prompt_direction_classifier(positive_embeddings: torch.Tensor, negative_embeddings: torch.Tensor) -> torch.Tensor:
    classifier = positive_embeddings - negative_embeddings
    classifier = classifier / classifier.norm(dim=-1, keepdim=True)
    return classifier


def forward_logits(
    model: torch.nn.Module,
    images: torch.Tensor,
    classifier: torch.Tensor,
    head: PromptSimilarityHead,
) -> torch.Tensor:
    image_features = model.encode_image(images)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    return head(image_features, classifier)


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location)
