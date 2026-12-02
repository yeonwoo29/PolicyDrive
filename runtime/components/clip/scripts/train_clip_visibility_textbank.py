#!/usr/bin/env python3
"""Train CLIP against a text bank built from visibility JSONL rows.

This script consumes visibility JSONL files such as:
- outputs/nuscenes_clip_keypoint_visibility_car_full_bboxocc50.jsonl
- outputs/kitti_clip_keypoint_visibility_full.jsonl

For each row it builds a text sentence from the active labels, then trains the
CLIP image encoder to match the correct text sentence out of the full text bank.
The text encoder stays frozen by default for efficiency and stability.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Sequence, TextIO

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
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

LABEL_TEXT = {
    "roof_front_left_occluded": "rooftop front left",
    "roof_front_right_occluded": "rooftop front right",
    "roof_rear_left_occluded": "rooftop rear left",
    "roof_rear_right_occluded": "rooftop rear right",
    "light_front_left_occluded": "light front left",
    "light_front_right_occluded": "light front right",
    "light_rear_left_occluded": "light rear left",
    "light_rear_right_occluded": "light rear right",
    "wheel_front_left_occluded": "wheel front left",
    "wheel_front_right_occluded": "wheel front right",
    "wheel_rear_left_occluded": "wheel rear left",
    "wheel_rear_right_occluded": "wheel rear right",
    "no_occlusion": "all twelve keypoints visible",
}


@dataclass
class Sample:
    record_id: str
    dataset_name: str
    crop_path: Optional[Path]
    original_image_path: Path
    crop_box_xyxy: Optional[List[float]]
    text_index: int
    label_targets: List[int]
    split: str


class VisibilityTextDataset(Dataset):
    def __init__(self, samples: Sequence[Sample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image = load_sample_image(sample)
        return {
            "record_id": sample.record_id,
            "dataset_name": sample.dataset_name,
            "image": image,
            "text_index": sample.text_index,
            "label_targets": torch.tensor(sample.label_targets, dtype=torch.float32),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jsonl-files",
        type=Path,
        nargs="+",
        default=[
            Path(r"C:\workspace\clip\outputs\nuscenes_clip_keypoint_visibility_car_full_bboxocc50.jsonl"),
            Path(r"C:\workspace\clip\outputs\kitti_clip_keypoint_visibility_full.jsonl"),
        ],
        help="Visibility JSONL files to merge for training.",
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name or local path.",
    )
    parser.add_argument(
        "--train-mode",
        choices=["vision_only", "full"],
        default="vision_only",
        help="vision_only freezes the text tower and trains the image tower. full trains all CLIP weights.",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--load-progress-every",
        type=int,
        default=50000,
        help="Print progress every N JSONL rows while building the merged dataset.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
        help="Print progress every N train/eval steps.",
    )
    parser.add_argument(
        "--source-balance-power",
        type=float,
        default=1.0,
        help="Train sampler weight exponent for dataset source balancing.",
    )
    parser.add_argument(
        "--combo-balance-power",
        type=float,
        default=0.25,
        help="Train sampler weight exponent for text-combination balancing.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path(r"C:\workspace\clip\runs\checkpoints\clip_visibility_textbank.pt"),
        help="Where to save the best checkpoint.",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\metrics_clip_visibility_textbank.json"),
        help="Where to save evaluation metrics as JSON.",
    )
    parser.add_argument(
        "--metrics-md",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\metrics_clip_visibility_textbank.md"),
        help="Where to save evaluation metrics as Markdown.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional plain-text log file. Terminal logs are always printed.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log(message: str, log_handle: Optional[TextIO] = None) -> None:
    print(message, flush=True)
    if log_handle is not None:
        log_handle.write(message + "\n")
        log_handle.flush()


def to_local_path(path_value: Optional[str]) -> Optional[Path]:
    if path_value is None:
        return None
    if path_value.startswith("/mnt/") and len(path_value) > 6:
        parts = PurePosixPath(path_value).parts
        drive = parts[2].upper() + ":"
        rest = parts[3:]
        return Path(drive + "\\", *rest)
    return Path(path_value)


def round_crop_box_to_tuple(crop_box_xyxy: Sequence[float]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(round(float(v))) for v in crop_box_xyxy]
    x2 = max(x2, x1 + 1)
    y2 = max(y2, y1 + 1)
    return x1, y1, x2, y2


def load_sample_image(sample: Sample) -> Image.Image:
    if sample.crop_path is not None and sample.crop_path.exists():
        return Image.open(sample.crop_path).convert("RGB")

    image = Image.open(sample.original_image_path).convert("RGB")
    if sample.crop_box_xyxy is None:
        return image

    image_w, image_h = image.size
    x1, y1, x2, y2 = round_crop_box_to_tuple(sample.crop_box_xyxy)
    x1 = min(max(x1, 0), image_w - 1)
    y1 = min(max(y1, 0), image_h - 1)
    x2 = min(max(x2, x1 + 1), image_w)
    y2 = min(max(y2, y1 + 1), image_h)
    return image.crop((x1, y1, x2, y2))


def row_to_text(row: dict) -> str:
    active_labels = [label for label in LABEL_NAMES if int(row["label_targets"].get(label, 0)) == 1]
    visible_labels = [label for label in LABEL_NAMES[:-1] if label not in active_labels]

    if active_labels == ["no_occlusion"] or (not active_labels):
        return "car. all twelve keypoints are visible."

    blocked_parts = [LABEL_TEXT[label] for label in active_labels if label != "no_occlusion"]
    text = "car. not visible keypoints: " + ", ".join(blocked_parts) + "."

    # A short visible summary stabilizes direction-specific wording without making the text too long.
    visible_subset = [LABEL_TEXT[label] for label in visible_labels[:3]]
    if visible_subset:
        text += " other visible examples: " + ", ".join(visible_subset) + "."
    return text


def load_samples(
    args: argparse.Namespace,
    log_handle: Optional[TextIO],
) -> tuple[List[Sample], List[Sample], List[str], torch.Tensor]:
    text_to_index: Dict[str, int] = {}
    text_bank: List[str] = []
    text_label_vectors: List[List[int]] = []
    train_samples: List[Sample] = []
    val_samples: List[Sample] = []
    missing_images = 0
    total_rows = 0

    for jsonl_path in args.jsonl_files:
        log(f"[load] reading {jsonl_path}", log_handle)
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                total_rows += 1
                row = json.loads(line)
                text = row_to_text(row)
                if text not in text_to_index:
                    text_to_index[text] = len(text_bank)
                    text_bank.append(text)
                    text_label_vectors.append([int(row["label_targets"].get(label, 0)) for label in LABEL_NAMES])

                crop_path = to_local_path(row.get("crop_path"))
                original_image_path = to_local_path(row.get("original_image_path"))
                crop_box_xyxy = row.get("crop_box_xyxy_in_original")

                if crop_path is not None and crop_path.exists():
                    image_ok = True
                else:
                    image_ok = original_image_path is not None and original_image_path.exists()

                if not image_ok or original_image_path is None:
                    missing_images += 1
                    continue

                sample = Sample(
                    record_id=row["record_id"],
                    dataset_name=row["dataset"],
                    crop_path=crop_path if (crop_path is not None and crop_path.exists()) else None,
                    original_image_path=original_image_path,
                    crop_box_xyxy=crop_box_xyxy,
                    text_index=text_to_index[text],
                    label_targets=[int(row["label_targets"].get(label, 0)) for label in LABEL_NAMES],
                    split=row["split"],
                )

                if row["split"] == "train":
                    if args.max_train_samples is None or len(train_samples) < args.max_train_samples:
                        train_samples.append(sample)
                elif row["split"] == "val":
                    if args.max_val_samples is None or len(val_samples) < args.max_val_samples:
                        val_samples.append(sample)

                if args.load_progress_every > 0 and total_rows % args.load_progress_every == 0:
                    log(
                        f"[load] rows={total_rows} train={len(train_samples)} val={len(val_samples)} text_bank={len(text_bank)}",
                        log_handle,
                    )

    if missing_images:
        log(f"[warn] skipped {missing_images} rows because the image file was missing.", log_handle)
    if not train_samples or not val_samples:
        raise ValueError("No train/val samples were loaded.")

    log(
        f"[load] done rows={total_rows} train={len(train_samples)} val={len(val_samples)} text_bank={len(text_bank)}",
        log_handle,
    )
    text_targets = torch.tensor(text_label_vectors, dtype=torch.float32)
    return train_samples, val_samples, text_bank, text_targets


def build_train_sampler(
    samples: Sequence[Sample],
    source_balance_power: float,
    combo_balance_power: float,
) -> WeightedRandomSampler:
    source_counts = Counter(sample.dataset_name for sample in samples)
    combo_counts = Counter(sample.text_index for sample in samples)

    weights = []
    for sample in samples:
        source_weight = (1.0 / float(source_counts[sample.dataset_name])) ** float(source_balance_power)
        combo_weight = (1.0 / float(combo_counts[sample.text_index])) ** float(combo_balance_power)
        weights.append(source_weight * combo_weight)

    weight_tensor = torch.tensor(weights, dtype=torch.double)
    weight_tensor = weight_tensor / weight_tensor.mean().clamp_min(1e-12)
    return WeightedRandomSampler(weights=weight_tensor, num_samples=len(samples), replacement=True)


def make_collate_fn(processor):
    def collate_fn(batch: Sequence[dict]) -> dict:
        images = [item["image"] for item in batch]
        encoded = processor(images=images, return_tensors="pt")
        return {
            "pixel_values": encoded["pixel_values"],
            "text_index": torch.tensor([int(item["text_index"]) for item in batch], dtype=torch.long),
            "label_targets": torch.stack([item["label_targets"] for item in batch], dim=0),
            "dataset_name": [item["dataset_name"] for item in batch],
            "record_id": [item["record_id"] for item in batch],
        }

    return collate_fn


def configure_model_trainability(model: CLIPModel, train_mode: str) -> None:
    if train_mode == "vision_only":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.vision_model.parameters():
            parameter.requires_grad = True
        for parameter in model.visual_projection.parameters():
            parameter.requires_grad = True
        model.logit_scale.requires_grad = True
    elif train_mode == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True
    else:
        raise ValueError(f"Unsupported train_mode={train_mode}")


def compute_text_bank_features(
    model: CLIPModel,
    processor,
    text_bank: Sequence[str],
    device: torch.device,
    train_mode: str,
) -> tuple[Dict[str, torch.Tensor], Optional[torch.Tensor]]:
    encoded = processor(text=list(text_bank), padding=True, truncation=True, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}

    if train_mode == "vision_only":
        model.eval()
        with torch.no_grad():
            features = model.get_text_features(**encoded)
            features = F.normalize(features, dim=-1)
        return encoded, features
    return encoded, None


def encode_text_features(
    model: CLIPModel,
    text_inputs: Dict[str, torch.Tensor],
) -> torch.Tensor:
    text_features = model.get_text_features(**text_inputs)
    return F.normalize(text_features, dim=-1)


def compute_logits(
    model: CLIPModel,
    pixel_values: torch.Tensor,
    text_features: torch.Tensor,
) -> torch.Tensor:
    image_features = model.get_image_features(pixel_values=pixel_values)
    image_features = F.normalize(image_features, dim=-1)
    return model.logit_scale.exp().clamp(max=100.0) * (image_features @ text_features.T)


def train_one_epoch(
    model: CLIPModel,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    text_inputs: Dict[str, torch.Tensor],
    cached_text_features: Optional[torch.Tensor],
    epoch_index: int,
    log_every: int,
    log_handle: Optional[TextIO],
) -> float:
    model.train()
    total_loss = 0.0
    batches = 0
    use_amp = device.type == "cuda"
    start_time = time.time()
    total_steps = len(train_loader)

    for step_index, batch in enumerate(train_loader, start=1):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        text_index = batch["text_index"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if cached_text_features is None:
            text_features = encode_text_features(model, text_inputs)
        else:
            text_features = cached_text_features

        if HAS_TORCH_AMP:
            autocast_context = autocast(device_type=device.type, enabled=use_amp)
        else:
            autocast_context = autocast(enabled=use_amp)
        with autocast_context:
            logits = compute_logits(model, pixel_values, text_features)
            loss = F.cross_entropy(logits, text_index)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach().cpu())
        batches += 1
        if log_every > 0 and (step_index % log_every == 0 or step_index == total_steps):
            elapsed = time.time() - start_time
            steps_per_sec = step_index / max(elapsed, 1e-6)
            avg_loss = total_loss / max(batches, 1)
            log(
                f"[train epoch {epoch_index:02d} step {step_index}/{total_steps}] "
                f"loss={float(loss.detach().cpu()):.4f} avg_loss={avg_loss:.4f} "
                f"steps_per_sec={steps_per_sec:.2f}",
                log_handle,
            )

    return total_loss / max(batches, 1)


@torch.no_grad()
def evaluate(
    model: CLIPModel,
    val_loader: DataLoader,
    device: torch.device,
    text_inputs: Dict[str, torch.Tensor],
    cached_text_features: Optional[torch.Tensor],
    text_targets: torch.Tensor,
    text_bank: Sequence[str],
    epoch_index: Optional[int],
    log_every: int,
    log_handle: Optional[TextIO],
) -> Dict[str, object]:
    model.eval()
    text_features = cached_text_features if cached_text_features is not None else encode_text_features(model, text_inputs)
    text_targets = text_targets.to(device)

    total_loss = 0.0
    batches = 0
    pred_text_indices: List[np.ndarray] = []
    true_text_indices: List[np.ndarray] = []
    class_probs_list: List[np.ndarray] = []
    label_probs_list: List[np.ndarray] = []
    gt_label_targets: List[np.ndarray] = []
    dataset_names: List[str] = []
    total_steps = len(val_loader)

    for step_index, batch in enumerate(val_loader, start=1):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        text_index = batch["text_index"].to(device, non_blocking=True)
        label_targets_batch = batch["label_targets"].to(device, non_blocking=True)

        logits = compute_logits(model, pixel_values, text_features)
        loss = F.cross_entropy(logits, text_index)
        probs = torch.softmax(logits, dim=1)
        label_probs = probs @ text_targets

        total_loss += float(loss.detach().cpu())
        batches += 1
        pred_text_indices.append(torch.argmax(logits, dim=1).cpu().numpy())
        true_text_indices.append(text_index.cpu().numpy())
        class_probs_list.append(probs.cpu().numpy())
        label_probs_list.append(label_probs.cpu().numpy())
        gt_label_targets.append(label_targets_batch.cpu().numpy())
        dataset_names.extend(batch["dataset_name"])
        if log_every > 0 and (step_index % log_every == 0 or step_index == total_steps):
            prefix = "[eval]" if epoch_index is None else f"[eval epoch {epoch_index:02d}]"
            log(
                f"{prefix} step {step_index}/{total_steps} avg_val_loss={total_loss / max(batches, 1):.4f}",
                log_handle,
            )

    pred_text_np = np.concatenate(pred_text_indices, axis=0)
    true_text_np = np.concatenate(true_text_indices, axis=0)
    label_probs_np = np.concatenate(label_probs_list, axis=0)
    gt_targets_np = np.concatenate(gt_label_targets, axis=0).astype(np.int32)

    predicted_targets_np = text_targets[pred_text_np].cpu().numpy().astype(np.int32)
    text_top1_accuracy = float((pred_text_np == true_text_np).mean())
    exact_match_accuracy = float((predicted_targets_np == gt_targets_np).all(axis=1).mean())

    threshold_sweep = [threshold_metrics(label_probs_np, gt_targets_np, threshold) for threshold in np.arange(0.10, 0.91, 0.05)]
    best_summary = max(threshold_sweep, key=lambda item: item["macro_f1"])
    per_label = compute_per_label_metrics(label_probs_np, gt_targets_np, threshold=float(best_summary["threshold"]))

    per_dataset: Dict[str, Dict[str, float]] = {}
    dataset_names_np = np.array(dataset_names)
    for dataset_name in sorted(set(dataset_names)):
        mask = dataset_names_np == dataset_name
        per_dataset[dataset_name] = {
            "text_top1_accuracy": float((pred_text_np[mask] == true_text_np[mask]).mean()),
            "exact_match_accuracy": float((predicted_targets_np[mask] == gt_targets_np[mask]).all(axis=1).mean()),
            "count": int(mask.sum()),
        }

    return {
        "val_loss": total_loss / max(batches, 1),
        "text_bank_size": len(text_bank),
        "text_top1_accuracy": text_top1_accuracy,
        "exact_match_accuracy": exact_match_accuracy,
        "per_dataset": per_dataset,
        "threshold_sweep": threshold_sweep,
        "best_threshold": best_summary["threshold"],
        "summary": {
            "threshold": best_summary["threshold"],
            "macro_f1": best_summary["macro_f1"],
            "micro_f1": best_summary["micro_f1"],
            "micro_precision": best_summary["micro_precision"],
            "micro_recall": best_summary["micro_recall"],
            "mAP": float(np.mean([item["ap"] for item in per_label.values()])),
            "text_top1_accuracy": text_top1_accuracy,
            "exact_match_accuracy": exact_match_accuracy,
        },
        "per_label": per_label,
    }


def compute_per_label_metrics(label_probs: np.ndarray, targets: np.ndarray, threshold: float) -> Dict[str, Dict[str, float | int]]:
    preds = (label_probs >= threshold).astype(np.int32)
    metrics: Dict[str, Dict[str, float | int]] = {}
    for index, label_name in enumerate(LABEL_NAMES):
        y_true = targets[:, index].astype(np.int32)
        y_pred = preds[:, index].astype(np.int32)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-8) if (precision + recall) > 0 else 0.0
        ap = float(average_precision_score(y_true, label_probs[:, index])) if len(np.unique(y_true)) > 1 else 0.0
        metrics[label_name] = {
            "valid_count": int(len(y_true)),
            "positive_count": int(y_true.sum()),
            "ap": ap,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
    return metrics


def threshold_metrics(label_probs: np.ndarray, targets: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = (label_probs >= threshold).astype(np.int32)
    flat_preds = preds.reshape(-1)
    flat_targets = targets.reshape(-1)

    tp = int(((flat_preds == 1) & (flat_targets == 1)).sum())
    fp = int(((flat_preds == 1) & (flat_targets == 0)).sum())
    fn = int(((flat_preds == 0) & (flat_targets == 1)).sum())

    micro_precision = tp / max(tp + fp, 1)
    micro_recall = tp / max(tp + fn, 1)
    micro_f1 = 2.0 * micro_precision * micro_recall / max(micro_precision + micro_recall, 1e-8) if (micro_precision + micro_recall) > 0 else 0.0

    macro_f1_values = []
    for index in range(targets.shape[1]):
        y_true = targets[:, index].astype(np.int32)
        y_pred = preds[:, index].astype(np.int32)
        tp_l = int(((y_true == 1) & (y_pred == 1)).sum())
        fp_l = int(((y_true == 0) & (y_pred == 1)).sum())
        fn_l = int(((y_true == 1) & (y_pred == 0)).sum())
        precision_l = tp_l / max(tp_l + fp_l, 1)
        recall_l = tp_l / max(tp_l + fn_l, 1)
        f1_l = 2.0 * precision_l * recall_l / max(precision_l + recall_l, 1e-8) if (precision_l + recall_l) > 0 else 0.0
        macro_f1_values.append(f1_l)

    return {
        "threshold": float(threshold),
        "macro_f1": float(np.mean(macro_f1_values)),
        "micro_f1": float(micro_f1),
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
    }


def save_checkpoint(
    checkpoint_path: Path,
    args: argparse.Namespace,
    history: Sequence[Dict[str, float]],
    model: CLIPModel,
    text_bank: Sequence[str],
    text_targets: torch.Tensor,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {
                "jsonl_files": [str(path) for path in args.jsonl_files],
                "model_name_or_path": args.model_name_or_path,
                "train_mode": args.train_mode,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "seed": args.seed,
                "source_balance_power": args.source_balance_power,
                "combo_balance_power": args.combo_balance_power,
            },
            "history": list(history),
            "label_names": list(LABEL_NAMES),
            "text_bank": list(text_bank),
            "text_targets": text_targets.cpu(),
            "model_state": model.state_dict(),
        },
        checkpoint_path,
    )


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
        f"- text_top1_accuracy: `{summary['text_top1_accuracy']:.4f}`",
        f"- exact_match_accuracy: `{summary['exact_match_accuracy']:.4f}`",
        "",
    ]
    metrics_md.parent.mkdir(parents=True, exist_ok=True)
    metrics_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    log_path = args.log_file
    if log_path is None:
        log_path = args.checkpoint_path.with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a", encoding="utf-8") as log_handle:
        try:
            log(f"[start] train_clip_visibility_textbank device={device}", log_handle)
            train_samples, val_samples, text_bank, text_targets = load_samples(args, log_handle)
            processor = AutoProcessor.from_pretrained(args.model_name_or_path)

            train_dataset = VisibilityTextDataset(train_samples)
            val_dataset = VisibilityTextDataset(val_samples)
            collate_fn = make_collate_fn(processor)
            train_sampler = build_train_sampler(
                train_samples,
                source_balance_power=args.source_balance_power,
                combo_balance_power=args.combo_balance_power,
            )

            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                sampler=train_sampler,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=args.num_workers > 0,
                collate_fn=collate_fn,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=args.num_workers > 0,
                collate_fn=collate_fn,
            )

            model = CLIPModel.from_pretrained(args.model_name_or_path)
            configure_model_trainability(model, args.train_mode)
            model.to(device)

            text_inputs, cached_text_features = compute_text_bank_features(
                model=model,
                processor=processor,
                text_bank=text_bank,
                device=device,
                train_mode=args.train_mode,
            )

            optimizer = torch.optim.AdamW(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                lr=args.lr,
                weight_decay=args.weight_decay,
            )

            if HAS_TORCH_AMP:
                scaler = GradScaler(device.type, enabled=device.type == "cuda")
            else:
                scaler = GradScaler(enabled=device.type == "cuda")

            best_val_loss = float("inf")
            best_state = None
            history: List[Dict[str, float]] = []

            log(
                f"[info] train={len(train_samples)} val={len(val_samples)} "
                f"text_bank={len(text_bank)} device={device} mode={args.train_mode}",
                log_handle,
            )

            for epoch in range(1, args.epochs + 1):
                log(f"[epoch {epoch:02d}] started", log_handle)
                train_loss = train_one_epoch(
                    model=model,
                    train_loader=train_loader,
                    optimizer=optimizer,
                    scaler=scaler,
                    device=device,
                    text_inputs=text_inputs,
                    cached_text_features=cached_text_features,
                    epoch_index=epoch,
                    log_every=args.log_every,
                    log_handle=log_handle,
                )
                eval_metrics = evaluate(
                    model=model,
                    val_loader=val_loader,
                    device=device,
                    text_inputs=text_inputs,
                    cached_text_features=cached_text_features,
                    text_targets=text_targets,
                    text_bank=text_bank,
                    epoch_index=epoch,
                    log_every=args.log_every,
                    log_handle=log_handle,
                )
                val_loss = float(eval_metrics["val_loss"])
                epoch_result = {
                    "epoch": float(epoch),
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                    "text_top1_accuracy": float(eval_metrics["text_top1_accuracy"]),
                    "exact_match_accuracy": float(eval_metrics["exact_match_accuracy"]),
                    "macro_f1": float(eval_metrics["summary"]["macro_f1"]),
                    "micro_f1": float(eval_metrics["summary"]["micro_f1"]),
                    "mAP": float(eval_metrics["summary"]["mAP"]),
                    "similarity_scale": float(model.logit_scale.exp().detach().cpu()),
                }
                history.append(epoch_result)
                log(
                    f"[epoch {epoch:02d}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                    f"text_top1={epoch_result['text_top1_accuracy']:.4f} exact_match={epoch_result['exact_match_accuracy']:.4f} "
                    f"macro_f1={epoch_result['macro_f1']:.4f} micro_f1={epoch_result['micro_f1']:.4f}",
                    log_handle,
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                    log(f"[epoch {epoch:02d}] new_best val_loss={val_loss:.4f}", log_handle)

            if best_state is None:
                raise RuntimeError("Training finished without a best checkpoint.")

            model.load_state_dict(best_state)
            model.to(device)
            final_metrics = evaluate(
                model=model,
                val_loader=val_loader,
                device=device,
                text_inputs=text_inputs,
                cached_text_features=cached_text_features,
                text_targets=text_targets,
                text_bank=text_bank,
                epoch_index=None,
                log_every=args.log_every,
                log_handle=log_handle,
            )

            output_metrics = {
                "fine_tuned": final_metrics,
                "history": history,
                "text_bank_preview": text_bank[:20],
            }
            save_checkpoint(args.checkpoint_path, args, history, model, text_bank, text_targets)
            write_metrics(args.metrics_json, args.metrics_md, output_metrics)

            summary = final_metrics["summary"]
            log(
                "[done] "
                f"threshold={summary['threshold']:.2f} "
                f"macro_f1={summary['macro_f1']:.4f} "
                f"micro_f1={summary['micro_f1']:.4f} "
                f"mAP={summary['mAP']:.4f} "
                f"text_top1={summary['text_top1_accuracy']:.4f} "
                f"exact_match={summary['exact_match_accuracy']:.4f}",
                log_handle,
            )
            log(f"[saved] checkpoint={args.checkpoint_path}", log_handle)
            log(f"[saved] metrics_json={args.metrics_json}", log_handle)
            log(f"[saved] metrics_md={args.metrics_md}", log_handle)
            log(f"[saved] log_file={log_path}", log_handle)
        except Exception:
            log("[error] training failed with an exception.", log_handle)
            log(traceback.format_exc(), log_handle)
            raise


if __name__ == "__main__":
    main()
