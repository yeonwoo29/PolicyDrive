#!/usr/bin/env python3
"""Train a CLIP multi-label occlusion classifier from JSONL pseudo-labels.

Expected data format matches `outputs/labels_multilabel_large.jsonl`:
- `crop_path`: image path
- `split`: train/val split name
- `label_targets`: dict[label_name] -> 0/1
- `label_mask`: dict[label_name] -> 0/1

The model uses CLIP image/text embeddings with a learnable similarity head:
    logits = exp(log_scale) * cosine(image, text) + bias

Loss is masked BCEWithLogitsLoss so ignored labels do not contribute.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, CLIPModel

try:
    from torch.amp import GradScaler, autocast

    HAS_TORCH_AMP = True
except ImportError:
    from torch.cuda.amp import GradScaler, autocast

    HAS_TORCH_AMP = False


LABEL_NAMES = [
    "roof_front_left_occluded",
    "roof_front_right_occluded",
    "roof_rear_left_occluded",
    "roof_rear_right_occluded",
    "light_front_left_occluded",
    "light_front_right_occluded",
    "light_rear_left_occluded",
    "light_rear_right_occluded",
    "wheel_front_left_occluded",
    "wheel_front_right_occluded",
    "wheel_rear_left_occluded",
    "wheel_rear_right_occluded",
    "no_occlusion",
]

DEFAULT_PROMPTS = [
    "Rooftop-Front-Left occlusion",
    "Rooftop-Front-Right occlusion",
    "Rooftop-Rear-Left occlusion",
    "Rooftop-Rear-Right occlusion",
    "Light-Front-Left occlusion",
    "Light-Front-Right occlusion",
    "Light-Rear-Left occlusion",
    "Light-Rear-Right occlusion",
    "Wheel-Front-Left occlusion",
    "Wheel-Front-Right occlusion",
    "Wheel-Rear-Left occlusion",
    "Wheel-Rear-Right occlusion",
    "No occlusion",
]

SCRIPT_DIR = Path(__file__).resolve().parent
CLIP_COMPONENT_ROOT = SCRIPT_DIR.parent


@dataclass
class Sample:
    record_id: str
    image_path: Path | None
    original_image_path: Path | None
    crop_box_xyxy: tuple[float, float, float, float] | None
    targets: torch.Tensor
    mask: torch.Tensor


class OcclusionDataset(Dataset):
    def __init__(self, samples: Sequence[Sample], processor) -> None:
        self.samples = list(samples)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_image(sample: Sample) -> Image.Image:
        if sample.image_path is not None:
            return Image.open(sample.image_path).convert("RGB")

        if sample.original_image_path is None or sample.crop_box_xyxy is None:
            raise FileNotFoundError(f"Sample {sample.record_id} is missing both crop_path and original crop metadata.")

        image = Image.open(sample.original_image_path).convert("RGB")
        width, height = image.size
        left_f, top_f, right_f, bottom_f = sample.crop_box_xyxy
        left = max(0, min(int(math.floor(left_f)), width - 1))
        top = max(0, min(int(math.floor(top_f)), height - 1))
        right = max(left + 1, min(int(math.ceil(right_f)), width))
        bottom = max(top + 1, min(int(math.ceil(bottom_f)), height))
        return image.crop((left, top, right, bottom))

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        sample = self.samples[index]
        image = self._load_image(sample)
        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return {
            "record_id": sample.record_id,
            "pixel_values": pixel_values,
            "targets": sample.targets,
            "mask": sample.mask,
        }


class SimilarityHead(nn.Module):
    def __init__(self, num_labels: int, initial_log_scale: float) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(float(initial_log_scale), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(num_labels, dtype=torch.float32))

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        scale = self.log_scale.exp().clamp(max=100.0)
        return scale * (image_features @ text_features.T) + self.bias


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels-jsonl",
        type=Path,
        default=CLIP_COMPONENT_ROOT / "outputs" / "labels_multilabel_large.jsonl",
        help="JSONL file containing crop_path, split, label_targets, and label_mask.",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=SCRIPT_DIR / "clip_occlusion_prompts_13.txt",
        help="Text file with exactly 13 prompts, one per line, matching label order.",
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name or local path.",
    )
    parser.add_argument(
        "--train-mode",
        choices=["head_only", "vision_only", "full"],
        default="vision_only",
        help="head_only: train only similarity head, vision_only: train image encoder + head, full: train CLIP + head.",
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-model", type=float, default=1e-5)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--no-occlusion-policy",
        choices=["exclusive", "independent"],
        default="exclusive",
        help="exclusive: no_occlusion is derived from the first 12 labels at eval time.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=CLIP_COMPONENT_ROOT / "runs" / "checkpoints" / "multilabel_clip_hf.pt",
        help="Where to save the best checkpoint.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint to resume model/head weights from.",
    )
    parser.add_argument(
        "--save-every-epoch-dir",
        type=Path,
        default=None,
        help="Optional directory to save a checkpoint after every epoch.",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=CLIP_COMPONENT_ROOT / "outputs" / "metrics_train_clip_multilabel.json",
        help="Where to save final validation metrics as JSON.",
    )
    parser.add_argument(
        "--metrics-md",
        type=Path,
        default=CLIP_COMPONENT_ROOT / "outputs" / "metrics_train_clip_multilabel.md",
        help="Where to save final validation metrics as Markdown.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="If > 0, print batch progress every N training steps.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Stop after this many epochs without validation-loss improvement.",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation-loss improvement required to reset early-stopping patience.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_local_path(path_value: str) -> Path:
    if sys.platform.startswith("linux"):
        windows_drive_match = re.match(r"^([A-Za-z]):[\\/](.*)$", path_value)
        if windows_drive_match:
            drive = windows_drive_match.group(1).lower()
            rest = windows_drive_match.group(2).replace("\\", "/")
            return Path(f"/mnt/{drive}/{rest}")
        return Path(path_value)

    if path_value.startswith("/mnt/") and len(path_value) > 6:
        parts = PurePosixPath(path_value).parts
        drive = parts[2].upper() + ":"
        rest = parts[3:]
        return Path(drive + "\\", *rest)
    return Path(path_value)


def log(message: str) -> None:
    print(message, flush=True)


def load_prompts(prompt_file: Path | None) -> List[str]:
    if prompt_file and prompt_file.exists():
        prompts = [line.strip() for line in prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        prompts = list(DEFAULT_PROMPTS)
    if len(prompts) != len(LABEL_NAMES):
        raise ValueError(f"Expected {len(LABEL_NAMES)} prompts, got {len(prompts)} from {prompt_file}.")
    return prompts


def build_samples(labels_jsonl: Path, split: str, max_samples: int | None) -> List[Sample]:
    samples: List[Sample] = []
    missing_paths = 0
    fallback_crops = 0
    with labels_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") != split:
                continue
            crop_path_value = row.get("crop_path")
            image_path = to_local_path(crop_path_value) if crop_path_value else None
            original_path_value = row.get("original_image_path")
            original_image_path = to_local_path(original_path_value) if original_path_value else None
            crop_box_value = row.get("crop_box_xyxy_in_original")

            resolved_image_path: Path | None = None
            resolved_original_path: Path | None = None
            resolved_crop_box: tuple[float, float, float, float] | None = None

            if image_path is not None and image_path.exists():
                resolved_image_path = image_path
            elif (
                original_image_path is not None
                and original_image_path.exists()
                and isinstance(crop_box_value, list)
                and len(crop_box_value) == 4
            ):
                resolved_original_path = original_image_path
                resolved_crop_box = tuple(float(value) for value in crop_box_value)
                fallback_crops += 1
            else:
                missing_paths += 1
                continue

            targets = torch.tensor([float(row["label_targets"][name]) for name in LABEL_NAMES], dtype=torch.float32)
            mask = torch.tensor([float(row["label_mask"][name]) for name in LABEL_NAMES], dtype=torch.float32)
            if mask.sum().item() == 0:
                continue
            samples.append(
                Sample(
                    record_id=row["record_id"],
                    image_path=resolved_image_path,
                    original_image_path=resolved_original_path,
                    crop_box_xyxy=resolved_crop_box,
                    targets=targets,
                    mask=mask,
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                break
    if not samples:
        raise ValueError(f"No usable samples found for split={split} in {labels_jsonl}.")
    if missing_paths:
        log(f"[warn] skipped {missing_paths} rows in split={split} because no usable image source was found.")
    if fallback_crops:
        log(f"[load] split={split} used original-image crop fallback for {fallback_crops} rows.")
    return samples


def make_loader(samples: Sequence[Sample], processor, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    dataset = OcclusionDataset(samples, processor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_weight)
    loss = loss * mask
    return loss.sum() / mask.sum().clamp_min(1.0)


def compute_pos_weight(samples: Sequence[Sample]) -> torch.Tensor:
    target_stack = torch.stack([sample.targets for sample in samples], dim=0)
    mask_stack = torch.stack([sample.mask for sample in samples], dim=0)
    positives = (target_stack * mask_stack).sum(dim=0)
    negatives = ((1.0 - target_stack) * mask_stack).sum(dim=0)
    return (negatives / positives.clamp_min(1.0)).float()


def configure_trainable_parameters(model: CLIPModel, train_mode: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False

    if train_mode in {"vision_only", "full"}:
        for parameter in model.vision_model.parameters():
            parameter.requires_grad = True
        for parameter in model.visual_projection.parameters():
            parameter.requires_grad = True

    if train_mode == "full":
        for parameter in model.text_model.parameters():
            parameter.requires_grad = True
        for parameter in model.text_projection.parameters():
            parameter.requires_grad = True

    model.logit_scale.requires_grad = False


def build_optimizer(model: CLIPModel, head: SimilarityHead, args: argparse.Namespace) -> torch.optim.Optimizer:
    param_groups = [{"params": list(head.parameters()), "lr": args.lr_head, "weight_decay": args.weight_decay}]
    model_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if model_params:
        param_groups.append({"params": model_params, "lr": args.lr_model, "weight_decay": args.weight_decay})
    return torch.optim.AdamW(param_groups)


def encode_text_features(model: CLIPModel, text_inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    text_features = model.get_text_features(**text_inputs)
    return F.normalize(text_features, dim=-1)


def forward_logits(
    model: CLIPModel,
    head: SimilarityHead,
    pixel_values: torch.Tensor,
    text_inputs: Dict[str, torch.Tensor],
    cached_text_features: torch.Tensor | None,
) -> torch.Tensor:
    image_features = model.get_image_features(pixel_values=pixel_values)
    image_features = F.normalize(image_features, dim=-1)
    text_features = cached_text_features if cached_text_features is not None else encode_text_features(model, text_inputs)
    return head(image_features, text_features)


def train_one_epoch(
    model: CLIPModel,
    head: SimilarityHead,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    text_inputs: Dict[str, torch.Tensor],
    cached_text_features: torch.Tensor | None,
    pos_weight: torch.Tensor,
    epoch: int,
    log_every: int,
) -> float:
    model.train()
    head.train()
    total_loss = 0.0
    batches = 0
    use_amp = device.type == "cuda"
    total_batches = len(loader)
    for step, batch in enumerate(loader, start=1):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if HAS_TORCH_AMP:
            autocast_context = autocast(device_type=device.type, enabled=use_amp)
        else:
            autocast_context = autocast(enabled=use_amp)
        with autocast_context:
            logits = forward_logits(model, head, pixel_values, text_inputs, cached_text_features)
            loss = masked_bce_loss(logits, targets, mask, pos_weight)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach().cpu())
        batches += 1
        if log_every > 0 and (step % log_every == 0 or step == total_batches):
            avg_loss = total_loss / max(batches, 1)
            log(f"[epoch {epoch:02d} step {step:05d}/{total_batches:05d}] train_loss={avg_loss:.4f}")
    return total_loss / max(batches, 1)


@torch.no_grad()
def collect_outputs(
    model: CLIPModel,
    head: SimilarityHead,
    loader: DataLoader,
    device: torch.device,
    text_inputs: Dict[str, torch.Tensor],
    cached_text_features: torch.Tensor | None,
    pos_weight: torch.Tensor,
) -> Dict[str, np.ndarray | float]:
    model.eval()
    head.eval()
    total_loss = 0.0
    batches = 0
    logits_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []
    mask_list: List[torch.Tensor] = []
    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        logits = forward_logits(model, head, pixel_values, text_inputs, cached_text_features)
        loss = masked_bce_loss(logits, targets, mask, pos_weight)
        total_loss += float(loss.detach().cpu())
        batches += 1
        logits_list.append(logits.cpu())
        targets_list.append(targets.cpu())
        mask_list.append(mask.cpu())

    logits_np = torch.cat(logits_list, dim=0).numpy()
    targets_np = torch.cat(targets_list, dim=0).numpy()
    mask_np = torch.cat(mask_list, dim=0).numpy()
    probs_np = 1.0 / (1.0 + np.exp(-logits_np))
    return {
        "val_loss": total_loss / max(batches, 1),
        "logits": logits_np,
        "probs": probs_np,
        "targets": targets_np,
        "mask": mask_np,
    }


def apply_no_occlusion_policy(probs: np.ndarray, policy: str) -> np.ndarray:
    adjusted = probs.copy()
    no_occ_index = len(LABEL_NAMES) - 1
    if policy == "exclusive":
        occ_probs = adjusted[:, :no_occ_index]
        adjusted[:, no_occ_index] = np.clip(1.0 - occ_probs.max(axis=1), 0.0, 1.0)
    return adjusted


def threshold_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    preds = probs >= threshold
    valid = mask.astype(bool)
    flat_targets = targets[valid].astype(np.int32)
    flat_preds = preds[valid].astype(np.int32)

    true_positive = int(((flat_preds == 1) & (flat_targets == 1)).sum())
    false_positive = int(((flat_preds == 1) & (flat_targets == 0)).sum())
    false_negative = int(((flat_preds == 0) & (flat_targets == 1)).sum())

    micro_precision = true_positive / max(true_positive + false_positive, 1)
    micro_recall = true_positive / max(true_positive + false_negative, 1)
    micro_f1 = (
        2.0 * micro_precision * micro_recall / max(micro_precision + micro_recall, 1e-8)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )

    per_label_f1: List[float] = []
    for label_index in range(len(LABEL_NAMES)):
        label_valid = valid[:, label_index]
        if not np.any(label_valid):
            continue
        label_targets = targets[label_valid, label_index].astype(np.int32)
        label_preds = preds[label_valid, label_index].astype(np.int32)
        tp = int(((label_preds == 1) & (label_targets == 1)).sum())
        fp = int(((label_preds == 1) & (label_targets == 0)).sum())
        fn = int(((label_preds == 0) & (label_targets == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-8) if (precision + recall) > 0 else 0.0
        per_label_f1.append(f1)
    macro_f1 = float(np.mean(per_label_f1)) if per_label_f1 else 0.0

    return {
        "threshold": float(threshold),
        "macro_f1": macro_f1,
        "micro_f1": float(micro_f1),
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
    }


def compute_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    no_occlusion_policy: str,
) -> Dict[str, object]:
    eval_probs = apply_no_occlusion_policy(probs, no_occlusion_policy)
    per_label: Dict[str, Dict[str, float | int]] = {}
    aps: List[float] = []
    default_threshold = 0.5

    for label_index, label_name in enumerate(LABEL_NAMES):
        label_valid = mask[:, label_index].astype(bool)
        if not np.any(label_valid):
            continue
        label_targets = targets[label_valid, label_index].astype(np.int32)
        label_scores = eval_probs[label_valid, label_index]
        label_preds = (label_scores >= default_threshold).astype(np.int32)

        tp = int(((label_preds == 1) & (label_targets == 1)).sum())
        fp = int(((label_preds == 1) & (label_targets == 0)).sum())
        fn = int(((label_preds == 0) & (label_targets == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-8) if (precision + recall) > 0 else 0.0

        if len(np.unique(label_targets)) > 1:
            ap = float(average_precision_score(label_targets, label_scores))
            aps.append(ap)
        else:
            ap = float("nan")

        per_label[label_name] = {
            "valid_count": int(label_valid.sum()),
            "positive_count": int(label_targets.sum()),
            "ap": ap,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    thresholds = [round(value, 2) for value in np.arange(0.10, 0.91, 0.05)]
    threshold_sweep = [threshold_metrics(eval_probs, targets, mask, threshold) for threshold in thresholds]
    best_summary = max(threshold_sweep, key=lambda item: item["macro_f1"])

    finite_aps = [ap for ap in aps if not math.isnan(ap)]
    return {
        "per_label": per_label,
        "threshold_sweep": threshold_sweep,
        "default_threshold": default_threshold,
        "best_threshold": best_summary["threshold"],
        "summary": {
            "threshold": best_summary["threshold"],
            "macro_f1": best_summary["macro_f1"],
            "micro_f1": best_summary["micro_f1"],
            "micro_precision": best_summary["micro_precision"],
            "micro_recall": best_summary["micro_recall"],
            "mAP": float(np.mean(finite_aps)) if finite_aps else float("nan"),
        },
    }


def save_checkpoint(
    checkpoint_path: Path,
    args: argparse.Namespace,
    history: Sequence[Dict[str, float]],
    model: CLIPModel,
    head: SimilarityHead,
    train_size: int,
    val_size: int,
    prompts: Sequence[str],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {
                "labels_jsonl": str(args.labels_jsonl),
                "model_name_or_path": args.model_name_or_path,
                "train_mode": args.train_mode,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr_model": args.lr_model,
                "lr_head": args.lr_head,
                "weight_decay": args.weight_decay,
                "seed": args.seed,
                "no_occlusion_policy": args.no_occlusion_policy,
                "prompts": list(prompts),
                "resume_checkpoint": str(args.resume_checkpoint) if args.resume_checkpoint else None,
            },
            "history": list(history),
            "label_names": list(LABEL_NAMES),
            "model_state": model.state_dict(),
            "head_state": head.state_dict(),
            "train_size": int(train_size),
            "val_size": int(val_size),
        },
        checkpoint_path,
    )


def convert_openai_clip_state_dict_to_hf(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    converted: Dict[str, torch.Tensor] = {}
    simple_map = {
        "logit_scale": "logit_scale",
        "token_embedding.weight": "text_model.embeddings.token_embedding.weight",
        "positional_embedding": "text_model.embeddings.position_embedding.weight",
        "ln_final.weight": "text_model.final_layer_norm.weight",
        "ln_final.bias": "text_model.final_layer_norm.bias",
        "visual.class_embedding": "vision_model.embeddings.class_embedding",
        "visual.conv1.weight": "vision_model.embeddings.patch_embedding.weight",
        "visual.positional_embedding": "vision_model.embeddings.position_embedding.weight",
        "visual.ln_pre.weight": "vision_model.pre_layrnorm.weight",
        "visual.ln_pre.bias": "vision_model.pre_layrnorm.bias",
        "visual.ln_post.weight": "vision_model.post_layernorm.weight",
        "visual.ln_post.bias": "vision_model.post_layernorm.bias",
    }

    for source_key, target_key in simple_map.items():
        if source_key in state_dict:
            converted[target_key] = state_dict[source_key]

    if "text_projection" in state_dict:
        converted["text_projection.weight"] = state_dict["text_projection"].T.contiguous()
    if "visual.proj" in state_dict:
        converted["visual_projection.weight"] = state_dict["visual.proj"].T.contiguous()

    text_pattern = re.compile(r"^transformer\.resblocks\.(\d+)\.(.+)$")
    vision_pattern = re.compile(r"^visual\.transformer\.resblocks\.(\d+)\.(.+)$")

    for source_key, value in state_dict.items():
        text_match = text_pattern.match(source_key)
        vision_match = vision_pattern.match(source_key)

        if text_match:
            layer_index = text_match.group(1)
            suffix = text_match.group(2)
            target_prefix = f"text_model.encoder.layers.{layer_index}"
        elif vision_match:
            layer_index = vision_match.group(1)
            suffix = vision_match.group(2)
            target_prefix = f"vision_model.encoder.layers.{layer_index}"
        else:
            continue

        if suffix == "attn.in_proj_weight":
            q_weight, k_weight, v_weight = value.chunk(3, dim=0)
            converted[f"{target_prefix}.self_attn.q_proj.weight"] = q_weight.contiguous()
            converted[f"{target_prefix}.self_attn.k_proj.weight"] = k_weight.contiguous()
            converted[f"{target_prefix}.self_attn.v_proj.weight"] = v_weight.contiguous()
            continue
        if suffix == "attn.in_proj_bias":
            q_bias, k_bias, v_bias = value.chunk(3, dim=0)
            converted[f"{target_prefix}.self_attn.q_proj.bias"] = q_bias.contiguous()
            converted[f"{target_prefix}.self_attn.k_proj.bias"] = k_bias.contiguous()
            converted[f"{target_prefix}.self_attn.v_proj.bias"] = v_bias.contiguous()
            continue

        suffix_map = {
            "attn.out_proj.weight": "self_attn.out_proj.weight",
            "attn.out_proj.bias": "self_attn.out_proj.bias",
            "ln_1.weight": "layer_norm1.weight",
            "ln_1.bias": "layer_norm1.bias",
            "mlp.c_fc.weight": "mlp.fc1.weight",
            "mlp.c_fc.bias": "mlp.fc1.bias",
            "mlp.c_proj.weight": "mlp.fc2.weight",
            "mlp.c_proj.bias": "mlp.fc2.bias",
            "ln_2.weight": "layer_norm2.weight",
            "ln_2.bias": "layer_norm2.bias",
        }
        target_suffix = suffix_map.get(suffix)
        if target_suffix is not None:
            converted[f"{target_prefix}.{target_suffix}"] = value

    return converted


def load_resume_checkpoint(
    resume_checkpoint: Path,
    model: CLIPModel,
    head: SimilarityHead,
) -> int:
    checkpoint = torch.load(resume_checkpoint, map_location="cpu")
    checkpoint_labels = checkpoint.get("label_names")
    if checkpoint_labels and list(checkpoint_labels) != LABEL_NAMES:
        raise ValueError(
            f"Checkpoint label order does not match current LABEL_NAMES: {resume_checkpoint}"
        )

    model_state = checkpoint["model_state"]
    if "visual.conv1.weight" in model_state:
        log(f"[resume] converting OpenAI CLIP checkpoint keys from {resume_checkpoint}")
        model_state = convert_openai_clip_state_dict_to_hf(model_state)

    model.load_state_dict(model_state, strict=True)
    head.load_state_dict(checkpoint["head_state"], strict=True)

    history = checkpoint.get("history", [])
    epoch_values = [
        float(item["epoch"])
        for item in history
        if isinstance(item, dict) and item.get("epoch") is not None
    ]
    if epoch_values:
        return int(max(epoch_values))
    return int(len(history))


def write_metrics(metrics_json: Path, metrics_md: Path, metrics: Dict[str, object]) -> None:
    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = metrics["fine_tuned"]["summary"]
    lines = [
        "# Evaluation Metrics",
        "",
        "## fine_tuned",
        f"- threshold: `{summary['threshold']}`",
        f"- macro_f1: `{summary['macro_f1']:.4f}`",
        f"- micro_f1: `{summary['micro_f1']:.4f}`",
        f"- mAP: `{summary['mAP']:.6f}`",
        "",
    ]
    metrics_md.parent.mkdir(parents=True, exist_ok=True)
    metrics_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    prompts = load_prompts(args.prompt_file)
    processor = AutoProcessor.from_pretrained(args.model_name_or_path)

    train_samples = build_samples(args.labels_jsonl, split="train", max_samples=args.max_train_samples)
    val_samples = build_samples(args.labels_jsonl, split="val", max_samples=args.max_val_samples)

    train_loader = make_loader(train_samples, processor, args.batch_size, args.num_workers, shuffle=True)
    val_loader = make_loader(val_samples, processor, args.batch_size, args.num_workers, shuffle=False)

    model = CLIPModel.from_pretrained(args.model_name_or_path)
    configure_trainable_parameters(model, args.train_mode)
    head = SimilarityHead(num_labels=len(LABEL_NAMES), initial_log_scale=float(model.logit_scale.detach().cpu()))

    resume_epoch_count = 0
    if args.resume_checkpoint is not None:
        if not args.resume_checkpoint.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_checkpoint}")
        resume_epoch_count = load_resume_checkpoint(args.resume_checkpoint, model, head)
        log(f"[resume] loaded {args.resume_checkpoint} prior_epochs={resume_epoch_count}")

    model.to(device)
    head.to(device)

    text_inputs = processor(text=prompts, padding=True, return_tensors="pt")
    text_inputs = {key: value.to(device) for key, value in text_inputs.items()}
    cached_text_features = None
    if args.train_mode in {"head_only", "vision_only"}:
        model.eval()
        with torch.no_grad():
            cached_text_features = encode_text_features(model, text_inputs)

    pos_weight = compute_pos_weight(train_samples).to(device)
    optimizer = build_optimizer(model, head, args)
    if HAS_TORCH_AMP:
        scaler = GradScaler(device.type, enabled=device.type == "cuda")
    else:
        scaler = GradScaler(enabled=device.type == "cuda")

    best_state = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history: List[Dict[str, float]] = []

    log(
        f"[info] train={len(train_samples)} val={len(val_samples)} device={device} "
        f"mode={args.train_mode} epochs_to_run={args.epochs}"
    )
    if args.save_every_epoch_dir is not None:
        args.save_every_epoch_dir.mkdir(parents=True, exist_ok=True)
        log(f"[info] epoch_checkpoints_dir={args.save_every_epoch_dir}")

    for epoch_offset in range(args.epochs):
        epoch = resume_epoch_count + epoch_offset + 1
        log(f"[epoch {epoch:02d}] started")
        train_loss = train_one_epoch(
            model=model,
            head=head,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            text_inputs=text_inputs,
            cached_text_features=cached_text_features,
            pos_weight=pos_weight,
            epoch=epoch,
            log_every=args.log_every,
        )
        val_outputs = collect_outputs(
            model=model,
            head=head,
            loader=val_loader,
            device=device,
            text_inputs=text_inputs,
            cached_text_features=cached_text_features,
            pos_weight=pos_weight,
        )
        val_loss = float(val_outputs["val_loss"])
        epoch_summary = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "similarity_scale": float(head.log_scale.exp().detach().cpu()),
        }
        history.append(epoch_summary)
        log(
            f"[epoch {epoch:02d}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} similarity_scale={epoch_summary['similarity_scale']:.4f}"
        )

        if args.save_every_epoch_dir is not None:
            epoch_checkpoint_path = args.save_every_epoch_dir / f"epoch_{epoch:03d}.pt"
            save_checkpoint(
                checkpoint_path=epoch_checkpoint_path,
                args=args,
                history=history,
                model=model,
                head=head,
                train_size=len(train_samples),
                val_size=len(val_samples),
                prompts=prompts,
            )
            log(f"[saved] epoch_checkpoint={epoch_checkpoint_path}")

        if val_loss < best_val_loss - args.early_stopping_min_delta:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            best_state = {
                "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "head_state": {key: value.detach().cpu() for key, value in head.state_dict().items()},
            }
        else:
            epochs_without_improvement += 1
            if args.early_stopping_patience is not None:
                log(
                    f"[early_stop] no val_loss improvement for "
                    f"{epochs_without_improvement}/{args.early_stopping_patience} epochs "
                    f"(best_val_loss={best_val_loss:.4f})"
                )
                if epochs_without_improvement >= args.early_stopping_patience:
                    log(f"[early_stop] stopping at epoch {epoch:02d}")
                    break

    if best_state is None:
        raise RuntimeError("Training finished without a best checkpoint state.")

    model.load_state_dict(best_state["model_state"])
    head.load_state_dict(best_state["head_state"])
    model.to(device)
    head.to(device)

    final_outputs = collect_outputs(
        model=model,
        head=head,
        loader=val_loader,
        device=device,
        text_inputs=text_inputs,
        cached_text_features=cached_text_features,
        pos_weight=pos_weight,
    )
    fine_tuned_metrics = compute_metrics(
        probs=final_outputs["probs"],
        targets=final_outputs["targets"],
        mask=final_outputs["mask"],
        no_occlusion_policy=args.no_occlusion_policy,
    )
    metrics = {
        "fine_tuned": fine_tuned_metrics,
        "history": history,
    }

    save_checkpoint(
        checkpoint_path=args.checkpoint_path,
        args=args,
        history=history,
        model=model,
        head=head,
        train_size=len(train_samples),
        val_size=len(val_samples),
        prompts=prompts,
    )
    write_metrics(args.metrics_json, args.metrics_md, metrics)

    summary = fine_tuned_metrics["summary"]
    log(
        "[done] "
        f"best_threshold={summary['threshold']:.2f} "
        f"macro_f1={summary['macro_f1']:.4f} "
        f"micro_f1={summary['micro_f1']:.4f} "
        f"mAP={summary['mAP']:.4f}"
    )
    log(f"[saved] checkpoint={args.checkpoint_path}")
    log(f"[saved] metrics_json={args.metrics_json}")
    log(f"[saved] metrics_md={args.metrics_md}")


if __name__ == "__main__":
    main()
