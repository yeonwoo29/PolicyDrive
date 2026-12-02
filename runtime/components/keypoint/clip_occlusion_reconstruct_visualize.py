from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, CLIPModel


REPO_ROOT = Path(__file__).resolve().parent
AE_SCRIPT_DIR = REPO_ROOT.parent / "clip" / "scripts" / "clip_gated_autoencoder"
if str(AE_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(AE_SCRIPT_DIR))

from train_clip_gated_vehicle_keypoint_autoencoder import (  # noqa: E402
    CLIP_SCORE_LABEL_NAMES as CAR_CLIP_LABELS,
    EDGE_INDEX_PAIRS as CAR_EDGES,
    KEYPOINT_NAMES as CAR_AE_KEYPOINT_NAMES,
    load_model_from_checkpoint,
    normalize_pair,
)


CAR_DETECTOR_TO_AE = [10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1]
CAR_AE_TO_DETECTOR = [10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1]

PED_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
PED_CLIP_LABELS = [f"{name.replace('_', ' ').title()} occlusion" for name in PED_KEYPOINT_NAMES] + ["No occlusion"]
PED_EDGES = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]
PED_TEMPLATE = np.asarray(
    [
        [0.50, 0.12],
        [0.44, 0.10],
        [0.56, 0.10],
        [0.39, 0.13],
        [0.61, 0.13],
        [0.34, 0.28],
        [0.66, 0.28],
        [0.28, 0.45],
        [0.72, 0.45],
        [0.24, 0.62],
        [0.76, 0.62],
        [0.40, 0.56],
        [0.60, 0.56],
        [0.40, 0.76],
        [0.60, 0.76],
        [0.40, 0.95],
        [0.60, 0.95],
    ],
    dtype=np.float32,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute CLIP occlusion cues, reconstruct keypoints, and visualize.")
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("outputs/visualize_clip"),
    )
    parser.add_argument("--car-predictions", type=Path, default=None)
    parser.add_argument("--ped-predictions", type=Path, default=None)
    parser.add_argument(
        "--car-ae-checkpoint",
        type=Path,
        default=Path(r"C:\workspace\clip\runs\checkpoints\carfusion_2ddet_clip_gated_autoencoder.pt"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ped-template-blend", type=float, default=0.55)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def pil_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def clip_scores(
    image: Image.Image,
    labels: list[str],
    model: CLIPModel,
    processor: AutoProcessor,
    device: torch.device,
) -> np.ndarray:
    inputs = processor(text=labels, images=image.convert("RGB"), padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        image_features = outputs.image_embeds.float()
        text_features = outputs.text_embeds.float()
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        scores = (image_features @ text_features.T).squeeze(0)
    return scores.detach().cpu().numpy().astype(np.float32)


def relative_occlusion_probs(scores: np.ndarray) -> np.ndarray:
    logits = scores[:-1] - scores[-1]
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def dict_scores(labels: list[str], values: np.ndarray) -> dict[str, float]:
    return {label: round(float(value), 6) for label, value in zip(labels, values)}


def dict_points(names: list[str], points: np.ndarray) -> dict[str, list[float]]:
    return {name: [round(float(x), 3), round(float(y), 3)] for name, (x, y) in zip(names, points)}


def car_pred_points(record: dict[str, Any]) -> np.ndarray:
    detections = record.get("detections", [])
    if not detections:
        raise ValueError(f"No car detection for {record.get('relative_path')}")
    return np.asarray(detections[0]["keypoints_xy"], dtype=np.float32)


def ped_pred_points(record: dict[str, Any]) -> np.ndarray:
    detections = record.get("detections", [])
    if not detections:
        raise ValueError(f"No pedestrian detection for {record.get('relative_path')}")
    raw_points = detections[0]["keypoints_xy"]
    if raw_points and isinstance(raw_points[0], dict):
        by_name = {item["name"]: item["xy"] for item in raw_points}
        return np.asarray([by_name[name] for name in PED_KEYPOINT_NAMES], dtype=np.float32)
    return np.asarray(raw_points, dtype=np.float32)


def template_from_bbox(bbox_xyxy: list[float], image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    x0 = max(0.0, min(float(width - 1), x0))
    y0 = max(0.0, min(float(height - 1), y0))
    x1 = max(x0 + 1.0, min(float(width), x1))
    y1 = max(y0 + 1.0, min(float(height), y1))
    box_w = x1 - x0
    box_h = y1 - y0
    return np.stack([x0 + PED_TEMPLATE[:, 0] * box_w, y0 + PED_TEMPLATE[:, 1] * box_h], axis=1).astype(np.float32)


def reconstruct_ped(points: np.ndarray, bbox_xyxy: list[float], image_size: tuple[int, int], probs: np.ndarray, blend: float) -> tuple[np.ndarray, np.ndarray]:
    template = template_from_bbox(bbox_xyxy, image_size)
    width, height = image_size
    invalid = (
        ~np.isfinite(points).all(axis=1)
        | (points[:, 0] < 0)
        | (points[:, 1] < 0)
        | (points[:, 0] >= width)
        | (points[:, 1] >= height)
    )
    gate = np.clip(probs * float(blend), 0.0, 0.85)
    gate[invalid] = 1.0
    restored = (1.0 - gate[:, None]) * points + gate[:, None] * template
    return restored.astype(np.float32), gate.astype(np.float32)


def draw_pose_panel(
    image: Image.Image,
    title: str,
    points: np.ndarray,
    edges: list[tuple[int, int]],
    point_names: list[str],
    occlusion_probs: np.ndarray | None = None,
    gate: np.ndarray | None = None,
) -> Image.Image:
    panel = image.convert("RGB").copy()
    draw = ImageDraw.Draw(panel)
    font = pil_font(11)
    title_font = pil_font(14)
    draw.rectangle([0, 0, panel.width, 24], fill=(255, 255, 255))
    draw.text((6, 4), title, fill=(0, 0, 0), font=title_font)
    for a, b in edges:
        pa = points[a]
        pb = points[b]
        if min(float(pa[0]), float(pa[1]), float(pb[0]), float(pb[1])) <= -1:
            continue
        draw.line([tuple(pa), tuple(pb)], fill=(0, 180, 255), width=2)
    for idx, (x, y) in enumerate(points):
        color = (255, 60, 60)
        if occlusion_probs is not None:
            occ = float(occlusion_probs[idx])
            color = (int(60 + 195 * occ), int(210 * (1.0 - occ)), 60)
        r = 3
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(0, 0, 0))
        label = str(idx)
        if gate is not None and float(gate[idx]) > 0.5:
            label += "*"
        draw.text((x + 4, y - 4), label, fill=(0, 0, 0), font=font)
    return panel


def make_comparison_image(
    image_path: Path,
    raw_points: np.ndarray,
    restored_points: np.ndarray,
    edges: list[tuple[int, int]],
    point_names: list[str],
    occlusion_probs: np.ndarray,
    gate: np.ndarray,
    out_path: Path,
) -> None:
    image = Image.open(image_path).convert("RGB")
    left = draw_pose_panel(image, "Detected keypoints", raw_points, edges, point_names, occlusion_probs=None)
    right = draw_pose_panel(image, "Reconstructed keypoints", restored_points, edges, point_names, occlusion_probs=occlusion_probs, gate=gate)
    canvas = Image.new("RGB", (left.width + right.width, max(left.height, right.height)), (245, 245, 245))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def top_cues(labels: list[str], probs: np.ndarray, n: int = 3) -> list[dict[str, float]]:
    order = np.argsort(-probs)[:n]
    return [{"label": labels[int(idx)], "prob": round(float(probs[int(idx)]), 4)} for idx in order]


def process_car(
    args: argparse.Namespace,
    model: CLIPModel,
    processor: AutoProcessor,
    device: torch.device,
    output_dir: Path,
) -> list[dict[str, Any]]:
    rows = load_jsonl(args.car_predictions)
    ae_model = load_model_from_checkpoint(args.car_ae_checkpoint, device)
    ae_model.eval()
    out_rows: list[dict[str, Any]] = []
    for record in rows:
        rel = record["relative_path"]
        image_path = args.image_root / rel
        image = Image.open(image_path).convert("RGB")
        scores = clip_scores(image, list(CAR_CLIP_LABELS), model, processor, device)
        with torch.no_grad():
            clip_tensor = torch.from_numpy(scores.reshape(1, -1)).to(device)
            _, car_probs_tensor = ae_model.calibrate_clip(clip_tensor)
        car_probs = car_probs_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)

        raw_detector = car_pred_points(record)
        raw_ae = raw_detector[CAR_DETECTOR_TO_AE]
        input_norm, _, center, scale = normalize_pair(raw_ae, raw_ae)
        input_tensor = torch.from_numpy(input_norm.reshape(1, -1).astype(np.float32)).to(device)
        with torch.no_grad():
            outputs = ae_model(input_tensor, clip_tensor)
        restored_ae = outputs["prediction"].view(12, 2).detach().cpu().numpy().astype(np.float32) * scale + center[None, :]
        gate = outputs["gate"].view(12).detach().cpu().numpy().astype(np.float32)

        viz_path = output_dir / "car_visualizations" / rel
        make_comparison_image(
            image_path=image_path,
            raw_points=raw_ae,
            restored_points=restored_ae,
            edges=list(CAR_EDGES),
            point_names=list(CAR_AE_KEYPOINT_NAMES),
            occlusion_probs=car_probs,
            gate=gate,
            out_path=viz_path,
        )
        out_rows.append(
            {
                "type": "car",
                "relative_path": rel,
                "clip_raw": dict_scores(list(CAR_CLIP_LABELS), scores),
                "occlusion_probability": dict_scores(list(CAR_AE_KEYPOINT_NAMES), car_probs),
                "restoration_gate": dict_scores(list(CAR_AE_KEYPOINT_NAMES), gate),
                "detected_keypoints": dict_points(list(CAR_AE_KEYPOINT_NAMES), raw_ae),
                "restored_keypoints": dict_points(list(CAR_AE_KEYPOINT_NAMES), restored_ae),
                "top_occlusion_cues": top_cues(list(CAR_AE_KEYPOINT_NAMES), car_probs),
                "visualization": str(viz_path),
            }
        )
    save_jsonl(output_dir / "car_clip_reconstruction.jsonl", out_rows)
    return out_rows


def process_ped(
    args: argparse.Namespace,
    model: CLIPModel,
    processor: AutoProcessor,
    device: torch.device,
    output_dir: Path,
) -> list[dict[str, Any]]:
    rows = load_jsonl(args.ped_predictions)
    out_rows: list[dict[str, Any]] = []
    for record in rows:
        rel = record["relative_path"]
        image_path = args.image_root / rel
        image = Image.open(image_path).convert("RGB")
        scores = clip_scores(image, PED_CLIP_LABELS, model, processor, device)
        probs = relative_occlusion_probs(scores)
        points = ped_pred_points(record)
        bbox = record["detections"][0]["bbox_xyxy"]
        restored, gate = reconstruct_ped(points, bbox, image.size, probs, args.ped_template_blend)

        viz_path = output_dir / "ped_visualizations" / rel
        make_comparison_image(
            image_path=image_path,
            raw_points=points,
            restored_points=restored,
            edges=PED_EDGES,
            point_names=PED_KEYPOINT_NAMES,
            occlusion_probs=probs,
            gate=gate,
            out_path=viz_path,
        )
        out_rows.append(
            {
                "type": "pedestrian",
                "relative_path": rel,
                "clip_raw": dict_scores(PED_CLIP_LABELS, scores),
                "occlusion_probability": dict_scores(PED_KEYPOINT_NAMES, probs),
                "restoration_gate": dict_scores(PED_KEYPOINT_NAMES, gate),
                "detected_keypoints": dict_points(PED_KEYPOINT_NAMES, points),
                "restored_keypoints": dict_points(PED_KEYPOINT_NAMES, restored),
                "top_occlusion_cues": top_cues(PED_KEYPOINT_NAMES, probs),
                "reconstruction_note": "Heuristic COCO skeleton-template reconstruction; no trained human reconstruction checkpoint is present.",
                "visualization": str(viz_path),
            }
        )
    save_jsonl(output_dir / "ped_clip_reconstruction.jsonl", out_rows)
    return out_rows


def write_markdown(output_dir: Path, car_rows: list[dict[str, Any]], ped_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# CLIP Occlusion Cue + Keypoint Reconstruction",
        "",
        "## Car",
        "",
        "| image | top occlusion cues | visualization |",
        "|---|---|---|",
    ]
    for row in car_rows:
        cues = ", ".join(f"{item['label']}={item['prob']:.4f}" for item in row["top_occlusion_cues"])
        lines.append(f"| {row['relative_path']} | {cues} | {row['visualization']} |")
    lines.extend(
        [
            "",
            "## Pedestrian",
            "",
            "Pedestrian reconstruction is heuristic because no trained human reconstruction checkpoint was found in this bundle.",
            "",
            "| image | top occlusion cues | visualization |",
            "|---|---|---|",
        ]
    )
    for row in ped_rows:
        cues = ", ".join(f"{item['label']}={item['prob']:.4f}" for item in row["top_occlusion_cues"])
        lines.append(f"| {row['relative_path']} | {cues} | {row['visualization']} |")
    (output_dir / "occlusion_cues.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.image_root = args.image_root.expanduser().resolve()
    args.car_predictions = (args.car_predictions or args.image_root / "car_keypoints" / "predictions.jsonl").expanduser().resolve()
    args.ped_predictions = (args.ped_predictions or args.image_root / "ped_keypoints" / "predictions.jsonl").expanduser().resolve()
    args.car_ae_checkpoint = args.car_ae_checkpoint.expanduser().resolve()
    output_dir = (args.output_dir or args.image_root / "clip_occlusion_reconstruction").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(args.clip_model).to(device)
    processor = AutoProcessor.from_pretrained(args.clip_model)
    model.eval()

    car_rows = process_car(args, model, processor, device, output_dir)
    ped_rows = process_ped(args, model, processor, device, output_dir)
    write_markdown(output_dir, car_rows, ped_rows)
    summary = {
        "image_root": str(args.image_root),
        "clip_model": args.clip_model,
        "car_ae_checkpoint": str(args.car_ae_checkpoint),
        "car_records": len(car_rows),
        "ped_records": len(ped_rows),
        "output_dir": str(output_dir),
        "car_jsonl": str(output_dir / "car_clip_reconstruction.jsonl"),
        "ped_jsonl": str(output_dir / "ped_clip_reconstruction.jsonl"),
        "markdown": str(output_dir / "occlusion_cues.md"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
