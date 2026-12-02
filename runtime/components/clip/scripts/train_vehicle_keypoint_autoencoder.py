#!/usr/bin/env python3
r"""Train and run a denoising autoencoder for 12 vehicle keypoints.

The model receives 12 semantic keypoints as xy coordinates and reconstructs a
cleaner, geometrically consistent 12-point vehicle shape.

Supported training modes:
1. Paired supervision:
   - input:  predicted/inferred keypoints
   - target: ground-truth keypoints
2. Denoising supervision:
   - input:  synthetically distorted GT keypoints
   - target: clean GT keypoints

Accepted keypoint field formats:
- dict[name] -> [x, y]
- list[[x, y], ...] with exactly 12 points in KEYPOINT_NAMES order
- flat list[24] in x1, y1, x2, y2, ... order

Examples
--------
Train from GT only by adding synthetic distortion:
python scripts/train_vehicle_keypoint_autoencoder.py train ^
  --jsonl outputs\kitti_template_keypoints_100_adjusted_wheel110_min150.jsonl ^
  --gt-field keypoints_2d_crop

Train from paired prediction / GT data:
python scripts/train_vehicle_keypoint_autoencoder.py train ^
  --jsonl outputs\pred_vs_gt.jsonl ^
  --pred-field pred_keypoints ^
  --gt-field gt_keypoints

Restore noisy keypoints with a saved checkpoint:
python scripts/train_vehicle_keypoint_autoencoder.py restore ^
  --checkpoint runs\checkpoints\vehicle_keypoint_autoencoder.pt ^
  --input-json outputs\pred_vs_gt.jsonl ^
  --input-field pred_keypoints ^
  --output-json outputs\pred_vs_gt_restored.jsonl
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
from torch import nn
from torch.utils.data import DataLoader, Dataset


KEYPOINT_NAMES = [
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

LEFT_INDICES = [0, 2, 4, 6, 8, 10]
RIGHT_INDICES = [1, 3, 5, 7, 9, 11]
FRONT_INDICES = [0, 1, 4, 5, 8, 9]
REAR_INDICES = [2, 3, 6, 7, 10, 11]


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
    split: Optional[str]


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.norm(x)
        x = self.act(x)
        return self.dropout(x)


class VehicleKeypointAutoEncoder(nn.Module):
    """MLP autoencoder with a residual decoder head.

    Input shape:  [batch, 24]  for 12 points * (x, y)
    Latent shape: [batch, latent_dim]
    Output shape: [batch, 24]
    """

    def __init__(
        self,
        num_keypoints: int = 12,
        hidden_dims: Sequence[int] = (128, 64),
        latent_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        input_dim = num_keypoints * 2
        encoder_layers: List[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.append(MLPBlock(prev_dim, hidden_dim, dropout))
            prev_dim = hidden_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: List[nn.Module] = []
        prev_dim = latent_dim
        for hidden_dim in reversed(tuple(hidden_dims)):
            decoder_layers.append(MLPBlock(prev_dim, hidden_dim, dropout))
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        delta = self.decoder(latent)
        return x + delta


class KeypointAutoEncoderDataset(Dataset):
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
            if self.training:
                rng = np.random.default_rng()
            else:
                rng = np.random.default_rng(self.base_seed + index)
            input_points = synthesize_distorted_points(target_points, rng, self.corruption)
        else:
            if example.input_points is None:
                raise ValueError(f"Example {example.record_id} is missing input points.")
            input_points = example.input_points.astype(np.float32, copy=True)

        input_norm, target_norm, center, scale = normalize_pair(input_points, target_points)
        return {
            "record_id": example.record_id,
            "input_norm": torch.from_numpy(input_norm.reshape(-1)),
            "target_norm": torch.from_numpy(target_norm.reshape(-1)),
            "input_points": torch.from_numpy(input_points),
            "target_points": torch.from_numpy(target_points),
            "center": torch.from_numpy(center),
            "scale": torch.tensor(scale, dtype=torch.float32),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the keypoint autoencoder.")
    train_parser.add_argument(
        "--jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\kitti_template_keypoints_100_adjusted_wheel110_min150.jsonl"),
        help="Training JSONL with GT keypoints, or paired prediction/GT keypoints.",
    )
    train_parser.add_argument(
        "--pred-field",
        type=str,
        default=None,
        help="Prediction keypoint field. If omitted, synthetic distortion is generated from GT.",
    )
    train_parser.add_argument(
        "--gt-field",
        type=str,
        default="keypoints_2d_crop",
        help="Ground-truth keypoint field.",
    )
    train_parser.add_argument(
        "--split-field",
        type=str,
        default=None,
        help="Optional field containing predefined split names such as train/val.",
    )
    train_parser.add_argument(
        "--train-split-values",
        type=str,
        nargs="+",
        default=["train"],
        help="Split-field values used for training when --split-field is set.",
    )
    train_parser.add_argument(
        "--val-split-values",
        type=str,
        nargs="+",
        default=["val"],
        help="Split-field values used for validation when --split-field is set.",
    )
    train_parser.add_argument("--epochs", type=int, default=200)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--latent-dim", type=int, default=16)
    train_parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs="+",
        default=[128, 64],
        help="Hidden dimensions of the encoder MLP. Decoder mirrors this shape.",
    )
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--train-ratio", type=float, default=0.9)
    train_parser.add_argument("--seed", type=int, default=13)
    train_parser.add_argument("--num-workers", type=int, default=0)
    train_parser.add_argument("--max-samples", type=int, default=None)
    train_parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    train_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(r"C:\workspace\clip\runs\checkpoints\vehicle_keypoint_autoencoder.pt"),
        help="Best checkpoint path.",
    )
    train_parser.add_argument(
        "--metrics-json",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\vehicle_keypoint_autoencoder_metrics.json"),
        help="Validation metrics JSON output path.",
    )
    train_parser.add_argument(
        "--pairwise-loss-weight",
        type=float,
        default=0.15,
        help="Weight for pairwise distance reconstruction loss.",
    )
    train_parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many epochs without a val-loss improvement larger than --early-stopping-min-delta. 0 disables early stopping.",
    )
    train_parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Minimum val-loss improvement required to reset early-stopping patience.",
    )
    train_parser.add_argument(
        "--point-noise-ratio",
        type=float,
        default=0.06,
        help="Per-point Gaussian noise as a ratio of keypoint span.",
    )
    train_parser.add_argument(
        "--translate-ratio",
        type=float,
        default=0.04,
        help="Global translation jitter as a ratio of keypoint span.",
    )
    train_parser.add_argument(
        "--scale-jitter",
        type=float,
        default=0.08,
        help="Independent x/y scale jitter standard deviation.",
    )
    train_parser.add_argument(
        "--rotate-std-deg",
        type=float,
        default=6.0,
        help="Rotation noise standard deviation in degrees.",
    )
    train_parser.add_argument(
        "--shear-std",
        type=float,
        default=0.05,
        help="Shear noise standard deviation.",
    )
    train_parser.add_argument(
        "--semantic-warp-ratio",
        type=float,
        default=0.06,
        help="Extra front/rear and left/right warp ratio.",
    )

    restore_parser = subparsers.add_parser("restore", help="Restore noisy keypoints from a checkpoint.")
    restore_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(r"C:\workspace\clip\runs\checkpoints\vehicle_keypoint_autoencoder.pt"),
        help="Checkpoint from the train command.",
    )
    restore_parser.add_argument(
        "--input-json",
        type=Path,
        required=True,
        help="JSON or JSONL file containing predicted keypoints.",
    )
    restore_parser.add_argument(
        "--input-field",
        type=str,
        default="pred_keypoints",
        help="Field name containing the input 12 keypoints.",
    )
    restore_parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Where to save JSON or JSONL with restored keypoints added.",
    )
    restore_parser.add_argument(
        "--output-field",
        type=str,
        default="restored_keypoints",
        help="Field name used to store the reconstructed keypoints.",
    )
    restore_parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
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

    if len(records) == 1:
        path.write_text(json.dumps(records[0], ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        path.write_text(json.dumps(list(records), ensure_ascii=False, indent=2), encoding="utf-8")


def parse_points(raw_value: Any) -> Optional[np.ndarray]:
    if raw_value is None:
        return None

    if isinstance(raw_value, dict):
        points: List[List[float]] = []
        for name in KEYPOINT_NAMES:
            point = raw_value.get(name)
            if point is None or len(point) != 2:
                return None
            points.append([float(point[0]), float(point[1])])
        return np.asarray(points, dtype=np.float32)

    if isinstance(raw_value, list):
        if len(raw_value) == len(KEYPOINT_NAMES):
            points = []
            for point in raw_value:
                if point is None or len(point) != 2:
                    return None
                points.append([float(point[0]), float(point[1])])
            return np.asarray(points, dtype=np.float32)

        if len(raw_value) == len(KEYPOINT_NAMES) * 2:
            return np.asarray(raw_value, dtype=np.float32).reshape(len(KEYPOINT_NAMES), 2)

    raise TypeError(f"Unsupported keypoint format: {type(raw_value).__name__}")


def get_record_id(record: Dict[str, Any], fallback_index: int) -> str:
    for key in ("record_id", "sample_annotation_token", "sample_token", "image_path", "crop_path"):
        value = record.get(key)
        if value:
            return str(value)
    return f"record_{fallback_index:06d}"


def build_examples(
    records: Sequence[Dict[str, Any]],
    pred_field: Optional[str],
    gt_field: str,
    split_field: Optional[str],
) -> Tuple[List[Example], int]:
    examples: List[Example] = []
    skipped = 0
    for index, record in enumerate(records):
        try:
            target_points = parse_points(record.get(gt_field))
            input_points = parse_points(record.get(pred_field)) if pred_field else None
        except (TypeError, ValueError):
            skipped += 1
            continue

        if target_points is None:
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
                split=str(record.get(split_field)) if split_field and record.get(split_field) is not None else None,
            )
        )
    return examples, skipped


def split_examples(
    examples: Sequence[Example],
    train_ratio: float,
    seed: int,
    split_field: Optional[str] = None,
    train_split_values: Optional[Sequence[str]] = None,
    val_split_values: Optional[Sequence[str]] = None,
) -> Tuple[List[Example], List[Example]]:
    if split_field:
        train_values = {value.lower() for value in (train_split_values or [])}
        val_values = {value.lower() for value in (val_split_values or [])}
        train_examples = [example for example in examples if example.split and example.split.lower() in train_values]
        val_examples = [example for example in examples if example.split and example.split.lower() in val_values]
        if train_examples and val_examples:
            return train_examples, val_examples
        raise ValueError(
            "Predefined split mode was requested, but train/val examples could not be formed. "
            "Check --split-field, --train-split-values, and --val-split-values."
        )
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("--train-ratio must be in the open interval (0, 1).")
    indices = list(range(len(examples)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split_index = max(1, min(len(indices) - 1, int(round(len(indices) * train_ratio))))
    train_examples = [examples[i] for i in indices[:split_index]]
    val_examples = [examples[i] for i in indices[split_index:]]
    return train_examples, val_examples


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
    distorted = center + rel + translation
    return distorted.astype(np.float32)


def compute_losses(
    prediction_norm: torch.Tensor,
    target_norm: torch.Tensor,
    pairwise_loss_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    point_loss = F.smooth_l1_loss(prediction_norm, target_norm)
    total_loss = point_loss
    metrics = {"point_loss": float(point_loss.detach().item()), "pairwise_loss": 0.0}
    if pairwise_loss_weight > 0.0:
        pred_points = prediction_norm.view(-1, len(KEYPOINT_NAMES), 2)
        target_points = target_norm.view(-1, len(KEYPOINT_NAMES), 2)
        pairwise_loss = F.smooth_l1_loss(torch.cdist(pred_points, pred_points), torch.cdist(target_points, target_points))
        total_loss = total_loss + pairwise_loss_weight * pairwise_loss
        metrics["pairwise_loss"] = float(pairwise_loss.detach().item())
    return total_loss, metrics


def evaluate(
    model: VehicleKeypointAutoEncoder,
    dataloader: DataLoader,
    device: torch.device,
    pairwise_loss_weight: float,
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

            prediction_norm = model(input_norm)
            loss, _ = compute_losses(prediction_norm, target_norm, pairwise_loss_weight)
            batch_size = input_norm.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            prediction_points = prediction_norm.view(-1, len(KEYPOINT_NAMES), 2)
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
    improvement_px = input_mae_px - mae_px
    return {
        "val_loss": mean_loss,
        "val_mae_px": mae_px,
        "val_rmse_px": rmse_px,
        "input_mae_px": input_mae_px,
        "mae_improvement_px": improvement_px,
    }


def describe_model(model: VehicleKeypointAutoEncoder) -> Dict[str, Any]:
    encoder_dims: List[int] = []
    decoder_dims: List[int] = []
    for module in model.encoder:
        if isinstance(module, MLPBlock):
            encoder_dims.append(module.linear.out_features)
        elif isinstance(module, nn.Linear):
            latent_dim = module.out_features
    for module in model.decoder:
        if isinstance(module, MLPBlock):
            decoder_dims.append(module.linear.out_features)

    return {
        "input_dim": len(KEYPOINT_NAMES) * 2,
        "encoder_hidden_dims": encoder_dims,
        "latent_dim": latent_dim,
        "decoder_hidden_dims": decoder_dims,
        "output_dim": len(KEYPOINT_NAMES) * 2,
        "residual_output": True,
        "num_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)

    records, _ = load_json_records(args.jsonl, max_records=args.max_samples)
    examples, skipped = build_examples(records, args.pred_field, args.gt_field, args.split_field)
    if len(examples) < 2:
        raise RuntimeError("Not enough valid examples to train. Check --pred-field and --gt-field.")

    train_examples, val_examples = split_examples(
        examples,
        args.train_ratio,
        args.seed,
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

    train_dataset = KeypointAutoEncoderDataset(
        train_examples,
        use_synthetic_input=use_synthetic_input,
        training=True,
        corruption=corruption,
        base_seed=args.seed,
    )
    val_dataset = KeypointAutoEncoderDataset(
        val_examples,
        use_synthetic_input=use_synthetic_input,
        training=False,
        corruption=corruption,
        base_seed=args.seed + 100_000,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = VehicleKeypointAutoEncoder(
        num_keypoints=len(KEYPOINT_NAMES),
        hidden_dims=tuple(args.hidden_dims),
        latent_dim=args.latent_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_state: Optional[Dict[str, Any]] = None
    best_val_loss = float("inf")
    patience_best_val_loss = float("inf")
    epochs_without_improvement = 0
    stopped_epoch: Optional[int] = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        for batch in train_loader:
            input_norm = batch["input_norm"].to(device)
            target_norm = batch["target_norm"].to(device)

            optimizer.zero_grad(set_to_none=True)
            prediction_norm = model(input_norm)
            loss, _ = compute_losses(prediction_norm, target_norm, args.pairwise_loss_weight)
            loss.backward()
            optimizer.step()

            batch_size = input_norm.shape[0]
            train_loss_sum += float(loss.item()) * batch_size
            train_samples += batch_size

        scheduler.step()
        train_loss = train_loss_sum / max(train_samples, 1)
        val_metrics = evaluate(model, val_loader, device, args.pairwise_loss_weight)
        epoch_metrics = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(epoch_metrics)

        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={train_loss:.6f} "
            f"val_loss={val_metrics['val_loss']:.6f} "
            f"val_mae_px={val_metrics['val_mae_px']:.4f} "
            f"input_mae_px={val_metrics['input_mae_px']:.4f}"
        )

        current_val_loss = float(val_metrics["val_loss"])
        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            best_state = {
                "model_state": {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
                "keypoint_names": KEYPOINT_NAMES,
                "hidden_dims": list(args.hidden_dims),
                "latent_dim": int(args.latent_dim),
                "dropout": float(args.dropout),
                "train_args": vars(args),
                "corruption": asdict(corruption),
                "model_structure": describe_model(model),
                "best_epoch": int(epoch),
                "best_metrics": val_metrics,
            }

        if current_val_loss < patience_best_val_loss - args.early_stopping_min_delta:
            patience_best_val_loss = current_val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            stopped_epoch = epoch
            print(
                f"early stopping at epoch {epoch:03d}: "
                f"no val_loss improvement > {args.early_stopping_min_delta:g} "
                f"for {args.early_stopping_patience} epochs"
            )
            break

    if best_state is None:
        raise RuntimeError("Training finished without producing a checkpoint.")

    maybe_mkdir(args.checkpoint)
    torch.save(best_state, args.checkpoint)

    metrics_payload = {
        "dataset_jsonl": str(args.jsonl),
        "pred_field": args.pred_field,
        "gt_field": args.gt_field,
        "split_field": args.split_field,
        "use_synthetic_input": use_synthetic_input,
        "total_records": len(records),
        "usable_records": len(examples),
        "skipped_records": skipped,
        "train_records": len(train_examples),
        "val_records": len(val_examples),
        "best_epoch": best_state["best_epoch"],
        "best_metrics": best_state["best_metrics"],
        "stopped_epoch": stopped_epoch,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "model_structure": best_state["model_structure"],
        "history": history,
    }
    maybe_mkdir(args.metrics_json)
    args.metrics_json.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved checkpoint: {args.checkpoint}")
    print(f"saved metrics: {args.metrics_json}")
    print(json.dumps(best_state["model_structure"], ensure_ascii=False, indent=2))


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> VehicleKeypointAutoEncoder:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = VehicleKeypointAutoEncoder(
        num_keypoints=len(KEYPOINT_NAMES),
        hidden_dims=tuple(checkpoint["hidden_dims"]),
        latent_dim=int(checkpoint["latent_dim"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def points_to_named_dict(points: np.ndarray) -> Dict[str, List[float]]:
    return {
        name: [round(float(point[0]), 4), round(float(point[1]), 4)]
        for name, point in zip(KEYPOINT_NAMES, points)
    }


def restore(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model = load_model_from_checkpoint(args.checkpoint, device)
    records, as_jsonl = load_json_records(args.input_json, max_records=args.max_records)
    restored_records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for index, record in enumerate(records):
            input_points = parse_points(record.get(args.input_field))
            if input_points is None:
                raise ValueError(f"Record {get_record_id(record, index)} is missing field {args.input_field!r}.")

            input_norm, _, center, scale = normalize_pair(input_points, input_points)
            input_tensor = torch.from_numpy(input_norm.reshape(1, -1)).to(device)
            prediction_norm = model(input_tensor).view(len(KEYPOINT_NAMES), 2).cpu().numpy()
            restored_points = prediction_norm * scale + center[None, :]

            updated = dict(record)
            updated[args.output_field] = points_to_named_dict(restored_points)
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
