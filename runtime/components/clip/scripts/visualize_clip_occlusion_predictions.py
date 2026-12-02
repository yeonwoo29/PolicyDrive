from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path, PurePosixPath

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, CLIPModel


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_clip_multilabel import (  # noqa: E402
    LABEL_NAMES,
    SimilarityHead,
    apply_no_occlusion_policy,
    encode_text_features,
    load_prompts,
    load_resume_checkpoint,
    threshold_metrics,
)


DEFAULT_CHECKPOINT = REPO_ROOT / "runs" / "checkpoints" / "best.pt"
DEFAULT_LABELS_JSONL = REPO_ROOT / "outputs" / "kitti_clip_keypoint_visibility_full.jsonl"
DEFAULT_PROMPT_FILE = SCRIPT_DIR / "clip_occlusion_prompts_13.txt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "clip_occlusion_best_val_visualizations_100"

KEYPOINT_TO_LABEL = {
    "Rooftop-Front-Left": "roof_front_left_occluded",
    "Rooftop-Front-Right": "roof_front_right_occluded",
    "Rooftop-Rear-Left": "roof_rear_left_occluded",
    "Rooftop-Rear-Right": "roof_rear_right_occluded",
    "Light-Front-Left": "light_front_left_occluded",
    "Light-Front-Right": "light_front_right_occluded",
    "Light-Rear-Left": "light_rear_left_occluded",
    "Light-Rear-Right": "light_rear_right_occluded",
    "Wheel-Front-Left": "wheel_front_left_occluded",
    "Wheel-Front-Right": "wheel_front_right_occluded",
    "Wheel-Rear-Left": "wheel_rear_left_occluded",
    "Wheel-Rear-Right": "wheel_rear_right_occluded",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize CLIP occlusion predictions on validation crop objects.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--labels-jsonl", type=Path, default=DEFAULT_LABELS_JSONL)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", default="val")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-eval-samples", type=int, default=-1)
    return parser.parse_args()


def to_local_path(path_value: str | None) -> Path | None:
    if not path_value:
        return None
    if sys.platform.startswith("linux"):
        if len(path_value) >= 3 and path_value[1] == ":":
            drive = path_value[0].lower()
            rest = path_value[3:].replace("\\", "/")
            return Path(f"/mnt/{drive}/{rest}")
        return Path(path_value)
    if path_value.startswith("/mnt/") and len(path_value) > 6:
        parts = PurePosixPath(path_value).parts
        drive = parts[2].upper() + ":"
        return Path(drive + "\\", *parts[3:])
    return Path(path_value)


def load_records(labels_jsonl: Path, split: str, max_eval_samples: int) -> list[dict]:
    records: list[dict] = []
    with labels_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split") != split:
                continue
            records.append(record)
            if max_eval_samples > 0 and len(records) >= max_eval_samples:
                break
    return records


def crop_record_image(record: dict) -> Image.Image:
    crop_path = to_local_path(record.get("crop_path"))
    if crop_path is not None and crop_path.exists():
        return Image.open(crop_path).convert("RGB")

    original_path = to_local_path(record.get("original_image_path"))
    crop_box = record.get("crop_box_xyxy_in_original")
    if original_path is None or crop_box is None:
        raise FileNotFoundError(f"Record is missing image crop metadata: {record.get('record_id')}")
    image = Image.open(original_path).convert("RGB")
    width, height = image.size
    left = max(0, min(int(np.floor(float(crop_box[0]))), width - 1))
    top = max(0, min(int(np.floor(float(crop_box[1]))), height - 1))
    right = max(left + 1, min(int(np.ceil(float(crop_box[2]))), width))
    bottom = max(top + 1, min(int(np.ceil(float(crop_box[3]))), height))
    return image.crop((left, top, right, bottom))


def record_targets(record: dict) -> tuple[np.ndarray, np.ndarray]:
    targets = np.asarray([float(record["label_targets"].get(label, 0)) for label in LABEL_NAMES], dtype=np.float32)
    mask = np.asarray([float(record["label_mask"].get(label, 1)) for label in LABEL_NAMES], dtype=np.float32)
    return targets, mask


def shorten_label(label: str) -> str:
    return (
        label.replace("_occluded", "")
        .replace("roof_", "roof ")
        .replace("light_", "light ")
        .replace("wheel_", "wheel ")
        .replace("_", " ")
    )


def find_font(size: int = 17) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        try:
            path = Path(candidate)
            if path.exists():
                return ImageFont.truetype(str(path), size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def draw_keypoint_overlay(crop: Image.Image, record: dict, preds: np.ndarray, scale: float) -> Image.Image:
    canvas = crop.copy()
    draw = ImageDraw.Draw(canvas)
    status_by_name = record.get("keypoint_status", {})
    for keypoint_name, status in status_by_name.items():
        point = status.get("crop_point_xy")
        if not point:
            continue
        x = float(point[0]) * scale
        y = float(point[1]) * scale
        label_name = KEYPOINT_TO_LABEL.get(keypoint_name)
        pred_positive = bool(label_name and preds[LABEL_NAMES.index(label_name)])
        gt_blocked = bool(status.get("blocked", 0))
        fill = (255, 70, 70) if gt_blocked else (70, 220, 100)
        outline = (255, 220, 0) if pred_positive else (20, 20, 20)
        radius = 5
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill, outline=outline, width=2)
    return canvas


def fit_crop(crop: Image.Image, max_side: int = 520) -> tuple[Image.Image, float]:
    width, height = crop.size
    scale = min(max_side / max(width, 1), max_side / max(height, 1))
    scale = max(scale, 1.0)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return crop.resize(new_size, Image.Resampling.BICUBIC), scale


def draw_text_rows(
    draw: ImageDraw.ImageDraw,
    rows: list[tuple[str, tuple[int, int, int]]],
    xy: tuple[int, int],
    font: ImageFont.ImageFont,
    line_height: int = 24,
) -> None:
    x, y = xy
    for text, color in rows:
        draw.text((x, y), text, fill=color, font=font)
        y += line_height


def render_visualization(
    record: dict,
    probs: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    threshold: float,
    output_path: Path,
) -> bool:
    crop = crop_record_image(record)
    crop_resized, scale = fit_crop(crop)
    crop_overlay = draw_keypoint_overlay(crop_resized, record, preds, scale)

    panel_width = 760
    margin = 24
    canvas_width = crop_overlay.width + panel_width + margin * 3
    canvas_height = max(crop_overlay.height + margin * 2, 760)
    canvas = Image.new("RGB", (canvas_width, canvas_height), (245, 245, 245))
    canvas.paste(crop_overlay, (margin, margin))
    draw = ImageDraw.Draw(canvas)
    font = find_font(17)
    small_font = find_font(14)
    title_font = find_font(22)

    correct = bool(np.all(preds == targets))
    border_color = (0, 160, 70) if correct else (220, 70, 60)
    draw.rectangle(
        (margin - 3, margin - 3, margin + crop_overlay.width + 3, margin + crop_overlay.height + 3),
        outline=border_color,
        width=4,
    )

    x0 = margin * 2 + crop_overlay.width
    y = margin
    draw.text((x0, y), "CLIP occlusion prediction", fill=(20, 20, 20), font=title_font)
    y += 36
    info_rows = [
        (f"record: {record.get('record_id')}", (40, 40, 40)),
        (f"sample: {record.get('sample_token')}  ann: {record.get('sample_annotation_token')}", (40, 40, 40)),
        (f"threshold: {threshold:.2f}  exact_match: {correct}", border_color),
        ("crop dots: GT visible=green, GT blocked=red, predicted blocked=yellow outline", (70, 70, 70)),
    ]
    draw_text_rows(draw, info_rows, (x0, y), small_font, line_height=21)
    y += 94

    gt_active = [shorten_label(label) for label, value in zip(LABEL_NAMES, targets) if value >= 0.5]
    pred_active = [shorten_label(label) for label, value in zip(LABEL_NAMES, preds) if value]
    draw.text((x0, y), "GT active:", fill=(40, 40, 40), font=font)
    y += 24
    draw.text((x0, y), ", ".join(gt_active) if gt_active else "(none)", fill=(40, 120, 40), font=small_font)
    y += 36
    draw.text((x0, y), "Pred active:", fill=(40, 40, 40), font=font)
    y += 24
    draw.text((x0, y), ", ".join(pred_active) if pred_active else "(none)", fill=(30, 80, 190), font=small_font)
    y += 42

    draw.text((x0, y), "Label scores", fill=(20, 20, 20), font=font)
    y += 30
    order = np.argsort(-probs)
    for label_index in order:
        label = LABEL_NAMES[int(label_index)]
        score = float(probs[int(label_index)])
        gt = int(targets[int(label_index)] >= 0.5)
        pred = int(preds[int(label_index)])
        if pred and gt:
            color = (0, 145, 70)
            tag = "TP"
        elif pred and not gt:
            color = (220, 110, 30)
            tag = "FP"
        elif (not pred) and gt:
            color = (210, 40, 40)
            tag = "FN"
        else:
            color = (95, 95, 95)
            tag = "TN"
        row = f"{tag} pred={pred} gt={gt} score={score:5.3f}  {shorten_label(label)}"
        draw.text((x0, y), row, fill=color, font=small_font)
        y += 22

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)
    return True


def exact_match(preds: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> float:
    valid = mask.astype(bool)
    matches = np.all((preds == targets) | (~valid), axis=1)
    return float(np.mean(matches)) if len(matches) else 0.0


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    labels_jsonl = args.labels_jsonl.expanduser().resolve()
    prompt_file = args.prompt_file.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    image_output_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(labels_jsonl, split=args.split, max_eval_samples=args.max_eval_samples)
    if not records:
        raise RuntimeError(f"No records found for split={args.split}: {labels_jsonl}")

    rng = random.Random(args.seed)
    selected_indices = set(rng.sample(range(len(records)), k=min(args.num_images, len(records))))

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_labels = checkpoint.get("label_names")
    if checkpoint_labels and list(checkpoint_labels) != LABEL_NAMES:
        raise ValueError("Checkpoint label order does not match LABEL_NAMES.")
    config = checkpoint.get("config", {})
    model_name = config.get("model_name_or_path", "openai/clip-vit-base-patch32")
    no_occlusion_policy = config.get("no_occlusion_policy", "exclusive")
    prompts = config.get("prompts") or load_prompts(prompt_file)

    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    head = SimilarityHead(num_labels=len(LABEL_NAMES), initial_log_scale=float(model.logit_scale.detach().cpu()))
    load_resume_checkpoint(checkpoint_path, model, head)
    model.to(device).eval()
    head.to(device).eval()

    text_inputs = processor(text=prompts, padding=True, return_tensors="pt")
    text_inputs = {key: value.to(device) for key, value in text_inputs.items()}
    with torch.no_grad():
        text_features = encode_text_features(model, text_inputs)

    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    selected_predictions: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for batch_start in range(0, len(records), args.batch_size):
        batch_records = records[batch_start : batch_start + args.batch_size]
        images = [crop_record_image(record) for record in batch_records]
        batch = processor(images=images, return_tensors="pt")
        pixel_values = batch["pixel_values"].to(device)
        with torch.no_grad():
            image_features = model.get_image_features(pixel_values=pixel_values)
            image_features = F.normalize(image_features, dim=-1)
            logits = head(image_features, text_features)
            raw_probs = torch.sigmoid(logits).cpu().numpy()
        probs = apply_no_occlusion_policy(raw_probs, no_occlusion_policy)

        targets_batch = []
        masks_batch = []
        for record in batch_records:
            targets, mask = record_targets(record)
            targets_batch.append(targets)
            masks_batch.append(mask)
        targets_np = np.stack(targets_batch, axis=0)
        masks_np = np.stack(masks_batch, axis=0)

        all_probs.append(probs)
        all_targets.append(targets_np)
        all_masks.append(masks_np)

        for local_index, record in enumerate(batch_records):
            absolute_index = batch_start + local_index
            if absolute_index in selected_indices:
                pred = probs[local_index] >= args.threshold
                selected_predictions[absolute_index] = (probs[local_index], pred, targets_np[local_index])

        if (batch_start // args.batch_size) % 10 == 0:
            print(f"[infer] processed {min(batch_start + args.batch_size, len(records))}/{len(records)}", flush=True)

    probs_all = np.concatenate(all_probs, axis=0)
    targets_all = np.concatenate(all_targets, axis=0)
    masks_all = np.concatenate(all_masks, axis=0)
    preds_all = probs_all >= args.threshold
    metrics = threshold_metrics(probs_all, targets_all, masks_all, args.threshold)
    metrics["exact_match"] = exact_match(preds_all, targets_all, masks_all)

    rendered = 0
    for index in sorted(selected_predictions):
        probs, preds, targets = selected_predictions[index]
        record = records[index]
        correct = bool(np.all(preds == targets))
        suffix = "ok" if correct else "err"
        output_path = image_output_dir / f"{rendered + 1:03d}_{suffix}_{record.get('record_id', index).replace(':', '_')}.jpg"
        render_visualization(record, probs, preds, targets, args.threshold, output_path)
        rendered += 1

    selected_indices_sorted = sorted(selected_predictions)
    selected_probs = np.stack([selected_predictions[index][0] for index in selected_indices_sorted], axis=0)
    selected_preds = selected_probs >= args.threshold
    selected_targets = np.stack([selected_predictions[index][2] for index in selected_indices_sorted], axis=0)
    selected_masks = np.ones_like(selected_targets, dtype=np.float32)
    selected_metrics = threshold_metrics(selected_probs, selected_targets, selected_masks, args.threshold)
    selected_metrics["exact_match"] = exact_match(selected_preds, selected_targets, selected_masks)

    summary = {
        "checkpoint": str(checkpoint_path),
        "labels_jsonl": str(labels_jsonl),
        "prompt_file": str(prompt_file),
        "model_name_or_path": model_name,
        "split": args.split,
        "threshold": args.threshold,
        "no_occlusion_policy": no_occlusion_policy,
        "num_eval_records": len(records),
        "num_visualizations": rendered,
        "output_dir": str(output_dir),
        "image_output_dir": str(image_output_dir),
        "metrics_all_eval_records": metrics,
        "metrics_visualized_subset": selected_metrics,
        "label_names": list(LABEL_NAMES),
        "prompts": list(prompts),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] rendered={rendered} image_output_dir={image_output_dir}", flush=True)
    print(f"[done] summary={output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
