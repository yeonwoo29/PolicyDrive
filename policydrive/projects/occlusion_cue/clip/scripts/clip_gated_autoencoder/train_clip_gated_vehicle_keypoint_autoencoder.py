#!/usr/bin/env python3
r"""Train and run a CLIP-gated vehicle keypoint autoencoder.

This script extends the baseline coordinate-only autoencoder with CLIP-derived
occlusion scores. The model uses those scores in two places:

1. feature input:
   - normalized keypoints  : 24 dims
   - CLIP raw scores       : 13 dims (12 occlusion prompts + no occlusion)
   - CLIP calibrated probs : 12 dims

2. gate branch:
   - a learned gate modulates how strongly each semantic keypoint is restored
   - higher occlusion similarity -> larger gate -> stronger correction
   - lower occlusion similarity  -> smaller gate -> weaker correction

Output equation:
    proposal = x + delta
    x_hat    = (1 - gate_xy) * x + gate_xy * proposal
             = x + gate_xy * delta

where `gate_xy` is the per-keypoint gate expanded from 12 semantic values to
24 xy channels.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .pipeline_core import (
        CLIP_SCORE_LABEL_NAMES,
        EDGE_INDEX_PAIRS,
        FRONT_INDICES,
        KEYPOINT_NAMES,
        LEFT_INDICES,
        REAR_INDICES,
        RIGHT_INDICES,
        ClipGatedVehicleKeypointAutoEncoder,
    )
except ImportError:  # Direct script execution.
    from pipeline_core import (
        CLIP_SCORE_LABEL_NAMES,
        EDGE_INDEX_PAIRS,
        FRONT_INDICES,
        KEYPOINT_NAMES,
        LEFT_INDICES,
        REAR_INDICES,
        RIGHT_INDICES,
        ClipGatedVehicleKeypointAutoEncoder,
    )

SCRIPT_DIR = Path(__file__).resolve().parent
CLIP_COMPONENT_ROOT = SCRIPT_DIR.parents[1]


@dataclass(frozen=True)
class CorruptionConfig:
    point_noise_ratio: float
    translate_ratio: float
    scale_jitter: float
    rotate_std_deg: float
    shear_std: float
    semantic_warp_ratio: float


@dataclass
class Example:
    record_id: str
    target_points: np.ndarray
    input_points: Optional[np.ndarray]
    clip_scores: np.ndarray
    split: Optional[str]
    occlusion_target: Optional[np.ndarray]


class ClipGatedAutoEncoderDataset(Dataset):
    def __init__(
        self,
        examples: Sequence[Example],
        use_synthetic_input: bool,
        training: bool,
        corruption: CorruptionConfig,
        base_seed: int,
    ) -> None:
        self.examples = list(examples)
        self.use_synthetic_input = use_synthetic_input
        self.training = training
        self.corruption = corruption
        self.base_seed = int(base_seed)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        example = self.examples[index]
        target_points = example.target_points.astype(np.float32, copy=True)

        if self.use_synthetic_input:
            rng = np.random.default_rng() if self.training else np.random.default_rng(self.base_seed + index)
            input_points = synthesize_distorted_points(target_points, rng, self.corruption)
        else:
            if example.input_points is None:
                raise ValueError(f"Example {example.record_id} is missing input points.")
            input_points = example.input_points.astype(np.float32, copy=True)

        input_norm, target_norm, center, scale = normalize_pair(input_points, target_points)
        occlusion_target = example.occlusion_target.astype(np.float32, copy=True) if example.occlusion_target is not None else np.full((len(KEYPOINT_NAMES),), -1.0, dtype=np.float32)
        return {
            "record_id": example.record_id,
            "input_norm": torch.from_numpy(input_norm.reshape(-1)),
            "target_norm": torch.from_numpy(target_norm.reshape(-1)),
            "input_points": torch.from_numpy(input_points),
            "target_points": torch.from_numpy(target_points),
            "center": torch.from_numpy(center),
            "scale": torch.tensor(scale, dtype=torch.float32),
            "clip_raw": torch.from_numpy(example.clip_scores.astype(np.float32, copy=True)),
            "occlusion_target": torch.from_numpy(occlusion_target),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the CLIP-gated autoencoder.")
    train_parser.add_argument("--jsonl", type=Path, required=True, help="Training JSONL containing keypoints and CLIP scores.")
    train_parser.add_argument("--pred-field", type=str, default=None, help="Prediction keypoint field. Omit to synthesize noisy input from GT.")
    train_parser.add_argument("--gt-field", type=str, default="gt_keypoints", help="Ground-truth keypoint field.")
    train_parser.add_argument("--clip-field", type=str, default="clip_cosine_similarity", help="Field containing CLIP raw similarity scores.")
    train_parser.add_argument("--occlusion-target-field", type=str, default=None, help="Optional field containing GT or pseudo occlusion weights in [0,1].")
    train_parser.add_argument("--split-field", type=str, default=None)
    train_parser.add_argument("--train-split-values", type=str, nargs="+", default=["train"])
    train_parser.add_argument("--val-split-values", type=str, nargs="+", default=["val"])
    train_parser.add_argument("--epochs", type=int, default=120)
    train_parser.add_argument("--batch-size", type=int, default=256)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--keypoint-hidden-dims", type=int, nargs="+", default=[128, 64])
    train_parser.add_argument("--keypoint-latent-dim", type=int, default=16)
    train_parser.add_argument("--clip-hidden-dims", type=int, nargs="+", default=[32, 32])
    train_parser.add_argument("--clip-latent-dim", type=int, default=16)
    train_parser.add_argument("--fusion-hidden-dims", type=int, nargs="+", default=[64])
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--min-gate", type=float, default=0.05)
    train_parser.add_argument("--train-ratio", type=float, default=0.9)
    train_parser.add_argument("--seed", type=int, default=13)
    train_parser.add_argument("--num-workers", type=int, default=0)
    train_parser.add_argument("--max-samples", type=int, default=None)
    train_parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    train_parser.add_argument("--checkpoint", type=Path, default=CLIP_COMPONENT_ROOT / "runs" / "checkpoints" / "clip_gated_vehicle_keypoint_autoencoder.pt")
    train_parser.add_argument("--metrics-json", type=Path, default=CLIP_COMPONENT_ROOT / "outputs" / "clip_gated_vehicle_keypoint_autoencoder_metrics.json")
    train_parser.add_argument("--clip-calibration-json", type=Path, default=None, help="Optional JSON with keys 'bias' and 'temperature', each length 12.")
    train_parser.add_argument("--early-stopping-patience", type=int, default=-1, help="Stop after N epochs without validation-loss improvement. Use -1 to disable.")
    train_parser.add_argument("--early-stopping-min-delta", type=float, default=0.0, help="Minimum val_loss decrease required to reset early stopping.")

    train_parser.add_argument("--visible-recon-weight", type=float, default=0.25, help="Base reconstruction weight for low-occlusion points.")
    train_parser.add_argument("--keep-loss-weight", type=float, default=0.35, help="Weight for preserving low-occlusion inputs.")
    train_parser.add_argument("--edge-loss-weight", type=float, default=0.10, help="Weight for edge-length consistency.")
    train_parser.add_argument("--pairwise-loss-weight", type=float, default=0.10, help="Weight for full pairwise geometry consistency.")
    train_parser.add_argument("--gate-loss-weight", type=float, default=0.05, help="Weight for gate supervision.")

    train_parser.add_argument("--point-noise-ratio", type=float, default=0.06)
    train_parser.add_argument("--translate-ratio", type=float, default=0.04)
    train_parser.add_argument("--scale-jitter", type=float, default=0.08)
    train_parser.add_argument("--rotate-std-deg", type=float, default=6.0)
    train_parser.add_argument("--shear-std", type=float, default=0.05)
    train_parser.add_argument("--semantic-warp-ratio", type=float, default=0.06)

    restore_parser = subparsers.add_parser("restore", help="Restore noisy keypoints with CLIP-gated autoencoder.")
    restore_parser.add_argument("--checkpoint", type=Path, required=True)
    restore_parser.add_argument("--input-json", type=Path, required=True)
    restore_parser.add_argument("--input-field", type=str, default="pred_keypoints")
    restore_parser.add_argument("--clip-field", type=str, default="clip_cosine_similarity")
    restore_parser.add_argument("--output-json", type=Path, required=True)
    restore_parser.add_argument("--output-field", type=str, default="restored_keypoints")
    restore_parser.add_argument("--gate-field", type=str, default="restoration_gate", help="Field storing the per-keypoint gate values.")
    restore_parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    restore_parser.add_argument("--max-records", type=int, default=None)
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_mkdir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_json_records(path: Path, max_records: Optional[int] = None) -> Tuple[List[Dict[str, Any]], bool]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                records.append(json.loads(line))
                if max_records is not None and len(records) >= max_records:
                    break
        return records, True

    content = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(content, list):
        if max_records is not None:
            content = content[:max_records]
        return content, False
    return [content], False


def save_json_records(path: Path, records: Sequence[Dict[str, Any]], as_jsonl: bool) -> None:
    maybe_mkdir(path)
    if as_jsonl:
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return
    payload: Any = records[0] if len(records) == 1 else list(records)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_points(raw_value: Any) -> Optional[np.ndarray]:
    if raw_value is None:
        return None
    if isinstance(raw_value, dict):
        return np.asarray([[float(raw_value[name][0]), float(raw_value[name][1])] for name in KEYPOINT_NAMES], dtype=np.float32)
    if isinstance(raw_value, list):
        if len(raw_value) == len(KEYPOINT_NAMES):
            return np.asarray([[float(point[0]), float(point[1])] for point in raw_value], dtype=np.float32)
        if len(raw_value) == len(KEYPOINT_NAMES) * 2:
            return np.asarray(raw_value, dtype=np.float32).reshape(len(KEYPOINT_NAMES), 2)
    raise TypeError(f"Unsupported point format: {type(raw_value).__name__}")


def _extract_by_keys(raw_dict: Dict[str, Any], keys: Sequence[str]) -> Optional[np.ndarray]:
    if all(key in raw_dict for key in keys):
        return np.asarray([float(raw_dict[key]) for key in keys], dtype=np.float32)
    return None


def parse_clip_scores(raw_value: Any) -> Optional[np.ndarray]:
    if raw_value is None:
        return None
    if isinstance(raw_value, dict):
        values = _extract_by_keys(raw_value, CLIP_SCORE_LABEL_NAMES)
        if values is not None:
            return values
        if "cosine_similarity" in raw_value and isinstance(raw_value["cosine_similarity"], dict):
            values = _extract_by_keys(raw_value["cosine_similarity"], CLIP_SCORE_LABEL_NAMES)
            if values is not None:
                return values
        raw_named = _extract_by_keys(raw_value, KEYPOINT_NAMES)
        if raw_named is not None:
            no_occ = float(raw_value.get("No occlusion", raw_value.get("no_occlusion", 0.0)))
            return np.concatenate([raw_named, np.asarray([no_occ], dtype=np.float32)], axis=0)
    if isinstance(raw_value, list):
        if len(raw_value) == len(CLIP_SCORE_LABEL_NAMES):
            return np.asarray(raw_value, dtype=np.float32)
        if len(raw_value) == len(KEYPOINT_NAMES):
            return np.concatenate([np.asarray(raw_value, dtype=np.float32), np.asarray([0.0], dtype=np.float32)], axis=0)
    raise TypeError(f"Unsupported CLIP score format: {type(raw_value).__name__}")


def parse_soft_weights(raw_value: Any) -> Optional[np.ndarray]:
    if raw_value is None:
        return None
    if isinstance(raw_value, dict):
        values = _extract_by_keys(raw_value, KEYPOINT_NAMES)
        if values is not None:
            return np.clip(values, 0.0, 1.0)
        values = _extract_by_keys(raw_value, CLIP_SCORE_LABEL_NAMES[: len(KEYPOINT_NAMES)])
        if values is not None:
            return np.clip(values, 0.0, 1.0)
    if isinstance(raw_value, list) and len(raw_value) == len(KEYPOINT_NAMES):
        return np.clip(np.asarray(raw_value, dtype=np.float32), 0.0, 1.0)
    raise TypeError(f"Unsupported occlusion target format: {type(raw_value).__name__}")


def get_record_id(record: Dict[str, Any], fallback_index: int) -> str:
    for key in ("record_id", "sample_annotation_token", "sample_token", "relative_path", "image_path", "crop_path"):
        value = record.get(key)
        if value:
            return str(value)
    return f"record_{fallback_index:06d}"


def build_examples(
    records: Sequence[Dict[str, Any]],
    pred_field: Optional[str],
    gt_field: str,
    clip_field: str,
    split_field: Optional[str],
    occlusion_target_field: Optional[str],
) -> Tuple[List[Example], int]:
    examples: List[Example] = []
    skipped = 0
    for index, record in enumerate(records):
        try:
            target_points = parse_points(record.get(gt_field))
            input_points = parse_points(record.get(pred_field)) if pred_field else None
            clip_scores = parse_clip_scores(record.get(clip_field))
            occlusion_target = parse_soft_weights(record.get(occlusion_target_field)) if occlusion_target_field else None
        except (TypeError, ValueError, KeyError):
            skipped += 1
            continue

        if target_points is None or clip_scores is None:
            skipped += 1
            continue
        if pred_field and input_points is None:
            skipped += 1
            continue

        examples.append(
            Example(
                record_id=get_record_id(record, index),
                target_points=target_points,
                input_points=input_points,
                clip_scores=clip_scores,
                split=str(record.get(split_field)) if split_field and record.get(split_field) is not None else None,
                occlusion_target=occlusion_target,
            )
        )
    return examples, skipped


def split_examples(
    examples: Sequence[Example],
    train_ratio: float,
    seed: int,
    split_field: Optional[str],
    train_split_values: Sequence[str],
    val_split_values: Sequence[str],
) -> Tuple[List[Example], List[Example]]:
    if split_field:
        train_values = {value.lower() for value in train_split_values}
        val_values = {value.lower() for value in val_split_values}
        train_examples = [example for example in examples if example.split and example.split.lower() in train_values]
        val_examples = [example for example in examples if example.split and example.split.lower() in val_values]
        if train_examples and val_examples:
            return train_examples, val_examples
        raise ValueError("Could not form predefined train/val splits from the provided split field.")

    if not 0.0 < train_ratio < 1.0:
        raise ValueError("--train-ratio must be in (0, 1).")
    indices = list(range(len(examples)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split_index = max(1, min(len(indices) - 1, int(round(len(indices) * train_ratio))))
    return [examples[i] for i in indices[:split_index]], [examples[i] for i in indices[split_index:]]


def normalize_pair(input_points: np.ndarray, target_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    center = input_points.mean(axis=0).astype(np.float32)
    spans = np.maximum(input_points.max(axis=0) - input_points.min(axis=0), 1.0)
    scale = float(max(float(spans[0]), float(spans[1]), 1.0))
    input_norm = (input_points - center[None, :]) / scale
    target_norm = (target_points - center[None, :]) / scale
    return input_norm.astype(np.float32), target_norm.astype(np.float32), center, scale


def synthesize_distorted_points(points: np.ndarray, rng: np.random.Generator, config: CorruptionConfig) -> np.ndarray:
    center = points.mean(axis=0, keepdims=True)
    rel = points - center
    spans = np.maximum(points.max(axis=0) - points.min(axis=0), 1.0)
    reference_scale = float(max(float(spans[0]), float(spans[1]), 1.0))

    theta = math.radians(float(rng.normal(0.0, config.rotate_std_deg)))
    cos_v = math.cos(theta)
    sin_v = math.sin(theta)
    rotation = np.array([[cos_v, -sin_v], [sin_v, cos_v]], dtype=np.float32)

    scale_x = max(0.7, 1.0 + float(rng.normal(0.0, config.scale_jitter)))
    scale_y = max(0.7, 1.0 + float(rng.normal(0.0, config.scale_jitter)))
    shear_x = float(rng.normal(0.0, config.shear_std))
    shear_y = float(rng.normal(0.0, config.shear_std))
    affine = np.array([[scale_x, shear_x], [shear_y, scale_y]], dtype=np.float32) @ rotation
    rel = rel @ affine.T
    rel = rel + rng.normal(0.0, config.point_noise_ratio * reference_scale, size=rel.shape).astype(np.float32)

    left_shift = float(rng.normal(0.0, config.semantic_warp_ratio * reference_scale))
    right_shift = float(rng.normal(0.0, config.semantic_warp_ratio * reference_scale))
    front_shift = float(rng.normal(0.0, config.semantic_warp_ratio * reference_scale))
    rear_shift = float(rng.normal(0.0, config.semantic_warp_ratio * reference_scale))
    rel[LEFT_INDICES, 0] += left_shift
    rel[RIGHT_INDICES, 0] += right_shift
    rel[FRONT_INDICES, 1] += front_shift
    rel[REAR_INDICES, 1] += rear_shift

    translation = rng.normal(0.0, config.translate_ratio * reference_scale, size=(1, 2)).astype(np.float32)
    return (center + rel + translation).astype(np.float32)


def _edge_lengths(points: torch.Tensor) -> torch.Tensor:
    starts = torch.tensor([pair[0] for pair in EDGE_INDEX_PAIRS], dtype=torch.long, device=points.device)
    ends = torch.tensor([pair[1] for pair in EDGE_INDEX_PAIRS], dtype=torch.long, device=points.device)
    return torch.linalg.norm(points[:, starts] - points[:, ends], dim=-1)


def compute_losses(
    outputs: Dict[str, torch.Tensor],
    input_norm: torch.Tensor,
    target_norm: torch.Tensor,
    occlusion_target: torch.Tensor,
    visible_recon_weight: float,
    keep_loss_weight: float,
    edge_loss_weight: float,
    pairwise_loss_weight: float,
    gate_loss_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    target_weights = torch.where(occlusion_target >= 0.0, occlusion_target, outputs["clip_probs"].detach())
    target_weights = target_weights.clamp(0.0, 1.0)
    recon_weights = visible_recon_weight + (1.0 - visible_recon_weight) * target_weights
    recon_weights_xy = recon_weights.repeat_interleave(2, dim=-1)
    keep_weights_xy = (1.0 - recon_weights).repeat_interleave(2, dim=-1)

    prediction = outputs["prediction"]

    rec_element = F.smooth_l1_loss(prediction, target_norm, reduction="none")
    rec_loss = (rec_element * recon_weights_xy).sum() / recon_weights_xy.sum().clamp_min(1.0)

    keep_element = F.smooth_l1_loss(prediction, input_norm, reduction="none")
    keep_loss = (keep_element * keep_weights_xy).sum() / keep_weights_xy.sum().clamp_min(1.0)

    pred_points = prediction.view(-1, len(KEYPOINT_NAMES), 2)
    target_points = target_norm.view(-1, len(KEYPOINT_NAMES), 2)
    edge_loss = F.smooth_l1_loss(_edge_lengths(pred_points), _edge_lengths(target_points))
    pairwise_loss = F.smooth_l1_loss(torch.cdist(pred_points, pred_points), torch.cdist(target_points, target_points))
    gate_loss = F.binary_cross_entropy(outputs["learned_gate"].clamp(1e-6, 1 - 1e-6), target_weights)

    total_loss = rec_loss
    total_loss = total_loss + keep_loss_weight * keep_loss
    total_loss = total_loss + edge_loss_weight * edge_loss
    total_loss = total_loss + pairwise_loss_weight * pairwise_loss
    total_loss = total_loss + gate_loss_weight * gate_loss

    return total_loss, {
        "rec_loss": float(rec_loss.detach().item()),
        "keep_loss": float(keep_loss.detach().item()),
        "edge_loss": float(edge_loss.detach().item()),
        "pairwise_loss": float(pairwise_loss.detach().item()),
        "gate_loss": float(gate_loss.detach().item()),
    }


def evaluate(
    model: ClipGatedVehicleKeypointAutoEncoder,
    dataloader: DataLoader,
    device: torch.device,
    visible_recon_weight: float,
    keep_loss_weight: float,
    edge_loss_weight: float,
    pairwise_loss_weight: float,
    gate_loss_weight: float,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    sum_abs_error_px = 0.0
    sum_sq_error_px = 0.0
    sum_input_abs_error_px = 0.0
    total_points = 0

    with torch.no_grad():
        for batch in dataloader:
            input_norm = batch["input_norm"].to(device)
            target_norm = batch["target_norm"].to(device)
            target_points = batch["target_points"].to(device)
            input_points = batch["input_points"].to(device)
            clip_raw = batch["clip_raw"].to(device)
            occlusion_target = batch["occlusion_target"].to(device)

            outputs = model(input_norm, clip_raw)
            loss, _ = compute_losses(
                outputs,
                input_norm,
                target_norm,
                occlusion_target,
                visible_recon_weight=visible_recon_weight,
                keep_loss_weight=keep_loss_weight,
                edge_loss_weight=edge_loss_weight,
                pairwise_loss_weight=pairwise_loss_weight,
                gate_loss_weight=gate_loss_weight,
            )

            batch_size = input_norm.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            prediction_points = outputs["prediction"].view(-1, len(KEYPOINT_NAMES), 2)
            point_errors = torch.linalg.norm(prediction_points - target_norm.view(-1, len(KEYPOINT_NAMES), 2), dim=-1)
            input_errors = torch.linalg.norm(input_points - target_points, dim=-1)
            scales = batch["scale"].to(device).view(-1, 1)

            point_errors_px = point_errors * scales
            sum_abs_error_px += float(point_errors_px.sum().item())
            sum_sq_error_px += float((point_errors_px**2).sum().item())
            sum_input_abs_error_px += float(input_errors.sum().item())
            total_points += int(point_errors_px.numel())

    mean_loss = total_loss / max(total_samples, 1)
    mae_px = sum_abs_error_px / max(total_points, 1)
    rmse_px = math.sqrt(sum_sq_error_px / max(total_points, 1))
    input_mae_px = sum_input_abs_error_px / max(total_points, 1)
    return {
        "val_loss": mean_loss,
        "val_mae_px": mae_px,
        "val_rmse_px": rmse_px,
        "input_mae_px": input_mae_px,
        "mae_improvement_px": input_mae_px - mae_px,
    }


def describe_model(model: ClipGatedVehicleKeypointAutoEncoder) -> Dict[str, Any]:
    return {
        "input_dim_keypoints": model.input_dim,
        "input_dim_clip_raw": model.clip_raw_dim,
        "input_dim_clip_probs": model.clip_prob_dim,
        "input_dim_clip_total": model.clip_input_dim,
        "output_dim": model.input_dim,
        "residual_output": True,
        "gated_output": True,
        "min_gate": model.min_gate,
        "num_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }


def load_clip_calibration(path: Optional[Path]) -> Tuple[List[float], List[float]]:
    if path is None:
        return [0.0] * len(KEYPOINT_NAMES), [1.0] * len(KEYPOINT_NAMES)
    payload = json.loads(path.read_text(encoding="utf-8"))
    bias = payload.get("bias", payload.get("clip_bias"))
    temperature = payload.get("temperature", payload.get("clip_temperature"))
    if bias is None or temperature is None:
        raise ValueError("Calibration JSON must contain 'bias' and 'temperature'.")
    if len(bias) != len(KEYPOINT_NAMES) or len(temperature) != len(KEYPOINT_NAMES):
        raise ValueError("Calibration arrays must each have length 12.")
    return [float(v) for v in bias], [float(v) for v in temperature]


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)

    records, _ = load_json_records(args.jsonl, max_records=args.max_samples)
    examples, skipped = build_examples(
        records,
        pred_field=args.pred_field,
        gt_field=args.gt_field,
        clip_field=args.clip_field,
        split_field=args.split_field,
        occlusion_target_field=args.occlusion_target_field,
    )
    if len(examples) < 2:
        raise RuntimeError("Not enough valid examples to train.")

    train_examples, val_examples = split_examples(
        examples,
        train_ratio=args.train_ratio,
        seed=args.seed,
        split_field=args.split_field,
        train_split_values=args.train_split_values,
        val_split_values=args.val_split_values,
    )

    corruption = CorruptionConfig(
        point_noise_ratio=args.point_noise_ratio,
        translate_ratio=args.translate_ratio,
        scale_jitter=args.scale_jitter,
        rotate_std_deg=args.rotate_std_deg,
        shear_std=args.shear_std,
        semantic_warp_ratio=args.semantic_warp_ratio,
    )
    use_synthetic_input = args.pred_field is None

    train_dataset = ClipGatedAutoEncoderDataset(train_examples, use_synthetic_input, True, corruption, args.seed)
    val_dataset = ClipGatedAutoEncoderDataset(val_examples, use_synthetic_input, False, corruption, args.seed + 100_000)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    clip_bias, clip_temperature = load_clip_calibration(args.clip_calibration_json)
    model = ClipGatedVehicleKeypointAutoEncoder(
        num_keypoints=len(KEYPOINT_NAMES),
        keypoint_hidden_dims=tuple(args.keypoint_hidden_dims),
        keypoint_latent_dim=args.keypoint_latent_dim,
        clip_hidden_dims=tuple(args.clip_hidden_dims),
        clip_latent_dim=args.clip_latent_dim,
        fusion_hidden_dims=tuple(args.fusion_hidden_dims),
        dropout=args.dropout,
        min_gate=args.min_gate,
        clip_bias=clip_bias,
        clip_temperature=clip_temperature,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_state: Optional[Dict[str, Any]] = None
    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []
    epochs_without_improvement = 0
    stopped_epoch: Optional[int] = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for batch in train_loader:
            input_norm = batch["input_norm"].to(device)
            target_norm = batch["target_norm"].to(device)
            clip_raw = batch["clip_raw"].to(device)
            occlusion_target = batch["occlusion_target"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(input_norm, clip_raw)
            loss, _ = compute_losses(
                outputs,
                input_norm,
                target_norm,
                occlusion_target,
                visible_recon_weight=args.visible_recon_weight,
                keep_loss_weight=args.keep_loss_weight,
                edge_loss_weight=args.edge_loss_weight,
                pairwise_loss_weight=args.pairwise_loss_weight,
                gate_loss_weight=args.gate_loss_weight,
            )
            loss.backward()
            optimizer.step()

            batch_size = input_norm.shape[0]
            train_loss_sum += float(loss.item()) * batch_size
            train_samples += batch_size

        scheduler.step()
        train_loss = train_loss_sum / max(train_samples, 1)
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            visible_recon_weight=args.visible_recon_weight,
            keep_loss_weight=args.keep_loss_weight,
            edge_loss_weight=args.edge_loss_weight,
            pairwise_loss_weight=args.pairwise_loss_weight,
            gate_loss_weight=args.gate_loss_weight,
        )
        epoch_metrics = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(epoch_metrics)

        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={train_loss:.6f} "
            f"val_loss={val_metrics['val_loss']:.6f} "
            f"val_mae_px={val_metrics['val_mae_px']:.4f} "
            f"input_mae_px={val_metrics['input_mae_px']:.4f}"
        )

        if val_metrics["val_loss"] < best_val_loss - float(args.early_stopping_min_delta):
            best_val_loss = val_metrics["val_loss"]
            epochs_without_improvement = 0
            best_state = {
                "model_state": {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
                "keypoint_names": KEYPOINT_NAMES,
                "clip_label_names": CLIP_SCORE_LABEL_NAMES,
                "keypoint_hidden_dims": list(args.keypoint_hidden_dims),
                "keypoint_latent_dim": int(args.keypoint_latent_dim),
                "clip_hidden_dims": list(args.clip_hidden_dims),
                "clip_latent_dim": int(args.clip_latent_dim),
                "fusion_hidden_dims": list(args.fusion_hidden_dims),
                "dropout": float(args.dropout),
                "min_gate": float(args.min_gate),
                "clip_bias": clip_bias,
                "clip_temperature": clip_temperature,
                "train_args": vars(args),
                "corruption": asdict(corruption),
                "model_structure": describe_model(model),
                "best_epoch": int(epoch),
                "best_metrics": val_metrics,
            }
        else:
            epochs_without_improvement += 1
            if args.early_stopping_patience >= 0 and epochs_without_improvement >= args.early_stopping_patience:
                stopped_epoch = int(epoch)
                print(
                    f"early stopping at epoch {epoch}: "
                    f"best_val_loss={best_val_loss:.6f}, "
                    f"patience={args.early_stopping_patience}, "
                    f"min_delta={float(args.early_stopping_min_delta):.6f}"
                )
                break

    if best_state is None:
        raise RuntimeError("Training finished without a checkpoint.")

    maybe_mkdir(args.checkpoint)
    torch.save(best_state, args.checkpoint)

    metrics_payload = {
        "dataset_jsonl": str(args.jsonl),
        "pred_field": args.pred_field,
        "gt_field": args.gt_field,
        "clip_field": args.clip_field,
        "occlusion_target_field": args.occlusion_target_field,
        "split_field": args.split_field,
        "use_synthetic_input": use_synthetic_input,
        "total_records": len(records),
        "usable_records": len(examples),
        "skipped_records": skipped,
        "train_records": len(train_examples),
        "val_records": len(val_examples),
        "best_epoch": best_state["best_epoch"],
        "stopped_epoch": stopped_epoch,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "best_metrics": best_state["best_metrics"],
        "model_structure": best_state["model_structure"],
        "history": history,
    }
    maybe_mkdir(args.metrics_json)
    args.metrics_json.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved checkpoint: {args.checkpoint}")
    print(f"saved metrics: {args.metrics_json}")
    print(json.dumps(best_state["model_structure"], ensure_ascii=False, indent=2))


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> ClipGatedVehicleKeypointAutoEncoder:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ClipGatedVehicleKeypointAutoEncoder(
        num_keypoints=len(KEYPOINT_NAMES),
        keypoint_hidden_dims=tuple(checkpoint["keypoint_hidden_dims"]),
        keypoint_latent_dim=int(checkpoint["keypoint_latent_dim"]),
        clip_hidden_dims=tuple(checkpoint["clip_hidden_dims"]),
        clip_latent_dim=int(checkpoint["clip_latent_dim"]),
        fusion_hidden_dims=tuple(checkpoint["fusion_hidden_dims"]),
        dropout=float(checkpoint["dropout"]),
        min_gate=float(checkpoint["min_gate"]),
        clip_bias=checkpoint["clip_bias"],
        clip_temperature=checkpoint["clip_temperature"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def points_to_named_dict(points: np.ndarray) -> Dict[str, List[float]]:
    return {name: [round(float(point[0]), 4), round(float(point[1]), 4)] for name, point in zip(KEYPOINT_NAMES, points)}


def gate_to_named_dict(gate_values: np.ndarray) -> Dict[str, float]:
    return {name: round(float(value), 6) for name, value in zip(KEYPOINT_NAMES, gate_values)}


def restore(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model = load_model_from_checkpoint(args.checkpoint, device)
    records, as_jsonl = load_json_records(args.input_json, max_records=args.max_records)
    restored_records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for index, record in enumerate(records):
            input_points = parse_points(record.get(args.input_field))
            clip_scores = parse_clip_scores(record.get(args.clip_field))
            if input_points is None:
                raise ValueError(f"Record {get_record_id(record, index)} is missing field {args.input_field!r}.")
            if clip_scores is None:
                raise ValueError(f"Record {get_record_id(record, index)} is missing field {args.clip_field!r}.")

            input_norm, _, center, scale = normalize_pair(input_points, input_points)
            input_tensor = torch.from_numpy(input_norm.reshape(1, -1)).to(device)
            clip_tensor = torch.from_numpy(clip_scores.reshape(1, -1).astype(np.float32)).to(device)
            outputs = model(input_tensor, clip_tensor)
            prediction_norm = outputs["prediction"].view(len(KEYPOINT_NAMES), 2).cpu().numpy()
            restored_points = prediction_norm * scale + center[None, :]
            gate_values = outputs["gate"].view(len(KEYPOINT_NAMES)).cpu().numpy()

            updated = dict(record)
            updated[args.output_field] = points_to_named_dict(restored_points)
            updated[args.gate_field] = gate_to_named_dict(gate_values)
            restored_records.append(updated)

    save_json_records(args.output_json, restored_records, as_jsonl=as_jsonl)
    print(f"saved restored keypoints: {args.output_json}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "train":
        train(args)
        return
    if args.command == "restore":
        restore(args)
        return
    raise RuntimeError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
