#!/usr/bin/env python3
r"""Compare baseline and CLIP-gated keypoint restorations quantitatively and visually."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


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

KEYPOINT_ABBREVIATIONS = {
    "Wheel-Front-Right": "WFR",
    "Wheel-Front-Left": "WFL",
    "Wheel-Rear-Right": "WRR",
    "Wheel-Rear-Left": "WRL",
    "Light-Front-Right": "LFR",
    "Light-Front-Left": "LFL",
    "Light-Rear-Right": "LRR",
    "Light-Rear-Left": "LRL",
    "Rooftop-Front-Right": "RFR",
    "Rooftop-Front-Left": "RFL",
    "Rooftop-Rear-Right": "RRR",
    "Rooftop-Rear-Left": "RRL",
}
KEYPOINT_COLORS = {
    "Wheel": (64, 160, 255),
    "Light": (255, 220, 64),
    "Rooftop": (80, 255, 80),
}
EDGE_INDEX_PAIRS = [
    (0, 1), (0, 2), (1, 3), (2, 3),
    (4, 5), (4, 6), (5, 7), (6, 7),
    (8, 9), (8, 10), (9, 11), (10, 11),
    (0, 4), (1, 5), (2, 6), (3, 7),
    (4, 8), (5, 9), (6, 10), (7, 11),
]

PRED_COLOR = (255, 160, 0)
BASELINE_COLOR = (80, 180, 255)
GATED_COLOR = (80, 255, 120)
TEXT_COLOR = (255, 255, 255)
TEXT_BG = (0, 0, 0)
EDGE_COLOR = (245, 245, 245)


def to_local_path(path_value: str | None) -> Path | None:
    if not path_value:
        return None
    if path_value.startswith("/mnt/") and len(path_value) > 6:
        parts = PurePosixPath(path_value).parts
        drive = parts[2].upper() + ":"
        rest = parts[3:]
        return Path(drive + "\\", *rest)
    windows_drive_match = re.match(r"^([A-Za-z]):[\\/](.*)$", path_value)
    if windows_drive_match:
        return Path(path_value)
    return Path(path_value)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_record_id_filter(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            ids.add(line)
    return ids


def parse_points(raw_value: Any) -> List[Tuple[float, float]]:
    if isinstance(raw_value, dict):
        return [(float(raw_value[name][0]), float(raw_value[name][1])) for name in KEYPOINT_NAMES]
    if isinstance(raw_value, list):
        if len(raw_value) == len(KEYPOINT_NAMES):
            return [(float(point[0]), float(point[1])) for point in raw_value]
        if len(raw_value) == len(KEYPOINT_NAMES) * 2:
            return [(float(raw_value[index]), float(raw_value[index + 1])) for index in range(0, len(raw_value), 2)]
    raise TypeError(f"Unsupported point format: {type(raw_value).__name__}")


def mean_point_error(points_a: Sequence[Tuple[float, float]], points_b: Sequence[Tuple[float, float]]) -> float:
    total = 0.0
    count = 0
    for point_a, point_b in zip(points_a, points_b):
        total += math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])
        count += 1
    return total / max(count, 1)


def choose_keypoint_color(name: str) -> Tuple[int, int, int]:
    return KEYPOINT_COLORS[name.split("-", 1)[0]]


def draw_keypoint_edges(draw: ImageDraw.ImageDraw, points: Sequence[Tuple[float, float]], width: int = 2) -> None:
    for start_index, end_index in EDGE_INDEX_PAIRS:
        start_point = points[start_index]
        end_point = points[end_index]
        draw.line((start_point[0], start_point[1], end_point[0], end_point[1]), fill=EDGE_COLOR, width=width)


def load_font(size: int = 18) -> ImageFont.ImageFont:
    for font_name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int] = TEXT_COLOR,
) -> None:
    bbox = draw.textbbox(xy, text, font=font)
    draw.rectangle((bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2), fill=TEXT_BG)
    draw.text(xy, text, fill=fill, font=font)


def draw_labeled_points(
    draw: ImageDraw.ImageDraw,
    points: Sequence[Tuple[float, float]],
    radius: int,
    font: ImageFont.ImageFont,
    canvas_size: Tuple[int, int],
    draw_labels: bool = True,
) -> None:
    canvas_width, canvas_height = canvas_size
    for name, (x, y) in zip(KEYPOINT_NAMES, points):
        color = choose_keypoint_color(name)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(0, 0, 0))
        if not draw_labels:
            continue
        label_x = int(min(max(x + 5, 4), max(canvas_width - 42, 4)))
        label_y = int(y - 13 if y >= 20 else y + 4)
        label_y = int(min(max(label_y, 4), max(canvas_height - 18, 4)))
        draw_text(draw, (label_x, label_y), KEYPOINT_ABBREVIATIONS[name], font, fill=color)


def make_panel(
    image: Image.Image,
    title: str,
    subtitle: str,
    points: Sequence[Tuple[float, float]],
    title_color: Tuple[int, int, int],
    gt_points: Sequence[Tuple[float, float]],
    font: ImageFont.ImageFont,
    label_font: ImageFont.ImageFont,
    draw_labels: bool,
    draw_panel_text: bool,
) -> Image.Image:
    panel = image.copy().convert("RGB")
    draw = ImageDraw.Draw(panel)
    draw_keypoint_edges(draw, points, width=2)
    draw_labeled_points(draw, points, radius=4, font=label_font, canvas_size=panel.size, draw_labels=draw_labels)
    if draw_panel_text:
        draw_text(draw, (10, 8), title, font)
        draw_text(draw, (10, 34), subtitle, font)
        if gt_points:
            draw_text(draw, (10, 60), f"vs GT {mean_point_error(points, gt_points):.2f}px", font)
    draw.rectangle((0, 0, panel.width - 1, panel.height - 1), outline=title_color, width=3)
    return panel


def make_gt_panel(
    image: Image.Image,
    title: str,
    points: Sequence[Tuple[float, float]],
    title_color: Tuple[int, int, int],
    font: ImageFont.ImageFont,
    label_font: ImageFont.ImageFont,
    draw_labels: bool,
    draw_panel_text: bool,
) -> Image.Image:
    panel = image.copy().convert("RGB")
    draw = ImageDraw.Draw(panel)
    draw_keypoint_edges(draw, points, width=2)
    draw_labeled_points(draw, points, radius=4, font=label_font, canvas_size=panel.size, draw_labels=draw_labels)
    if draw_panel_text:
        draw_text(draw, (10, 8), title, font)
        draw_text(draw, (10, 34), "Reference", font)
    draw.rectangle((0, 0, panel.width - 1, panel.height - 1), outline=title_color, width=3)
    return panel


def stack_panels(panels: Sequence[Image.Image], gap: int = 8) -> Image.Image:
    widths = [panel.width for panel in panels]
    heights = [panel.height for panel in panels]
    canvas = Image.new("RGB", (sum(widths) + gap * (len(panels) - 1), max(heights)), (24, 24, 24))
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width + gap
    return canvas


def build_metrics(records: Sequence[Dict[str, Any]], pred_key: str) -> Dict[str, float]:
    point_count = 0
    error_sum = 0.0
    error_sq_sum = 0.0
    for record in records:
        pred_points = parse_points(record[pred_key])
        gt_points = parse_points(record["gt_keypoints"])
        for pred_point, gt_point in zip(pred_points, gt_points):
            err = math.hypot(pred_point[0] - gt_point[0], pred_point[1] - gt_point[1])
            error_sum += err
            error_sq_sum += err * err
            point_count += 1
    mae = error_sum / max(point_count, 1)
    rmse = math.sqrt(error_sq_sum / max(point_count, 1))
    return {"mae_px": mae, "rmse_px": rmse, "point_count": point_count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-jsonl", type=Path, required=True)
    parser.add_argument("--gated-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--num-visuals", type=int, default=40)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--selection-mode", choices=["best_gated", "random", "worst_gated"], default="best_gated")
    parser.add_argument("--record-id-file", type=Path, default=None)
    parser.add_argument("--hide-keypoint-labels", action="store_true")
    parser.add_argument("--hide-panel-text", action="store_true")
    args = parser.parse_args()

    baseline_rows = load_jsonl(args.baseline_jsonl)
    gated_rows = load_jsonl(args.gated_jsonl)
    if len(baseline_rows) != len(gated_rows):
        raise ValueError("Baseline and gated row counts differ.")
    allowed_record_ids = load_record_id_filter(args.record_id_file)

    gated_by_id = {row["record_id"]: row for row in gated_rows}
    merged_rows: List[Dict[str, Any]] = []
    for baseline_row in baseline_rows:
        record_id = baseline_row["record_id"]
        gated_row = gated_by_id.get(record_id)
        if gated_row is None:
            continue
        if allowed_record_ids is not None and record_id not in allowed_record_ids:
            continue
        if args.split and baseline_row.get("split") != args.split:
            continue
        merged_rows.append(
            {
                "record_id": record_id,
                "split": baseline_row.get("split"),
                "image_path": baseline_row.get("image_path"),
                "pred_keypoints": baseline_row["pred_keypoints"],
                "baseline_restored_keypoints": baseline_row["restored_keypoints"],
                "gated_restored_keypoints": gated_row["restored_keypoints"],
                "gt_keypoints": baseline_row["gt_keypoints"],
            }
        )

    if not merged_rows:
        raise RuntimeError(f"No merged rows found for split={args.split!r}.")

    pred_metrics = build_metrics(merged_rows, "pred_keypoints")
    baseline_metrics = build_metrics(merged_rows, "baseline_restored_keypoints")
    gated_metrics = build_metrics(merged_rows, "gated_restored_keypoints")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "split": args.split,
        "records": len(merged_rows),
        "input": pred_metrics,
        "baseline": baseline_metrics,
        "clip_gated": gated_metrics,
        "baseline_improvement_px": pred_metrics["mae_px"] - baseline_metrics["mae_px"],
        "clip_gated_improvement_px": pred_metrics["mae_px"] - gated_metrics["mae_px"],
        "clip_gated_vs_baseline_px": baseline_metrics["mae_px"] - gated_metrics["mae_px"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    scored_rows: List[Tuple[float, float, Dict[str, Any]]] = []
    for row in merged_rows:
        pred_points = parse_points(row["pred_keypoints"])
        baseline_points = parse_points(row["baseline_restored_keypoints"])
        gated_points = parse_points(row["gated_restored_keypoints"])
        gt_points = parse_points(row["gt_keypoints"])
        pred_err = mean_point_error(pred_points, gt_points)
        baseline_err = mean_point_error(baseline_points, gt_points)
        gated_err = mean_point_error(gated_points, gt_points)
        scored_rows.append((baseline_err - gated_err, pred_err - gated_err, row))

    if args.selection_mode == "best_gated":
        scored_rows.sort(key=lambda item: (item[0], item[1]), reverse=True)
    elif args.selection_mode == "worst_gated":
        scored_rows.sort(key=lambda item: (item[0], item[1]))
    else:
        random.Random(args.seed).shuffle(scored_rows)
    top_rows = scored_rows[: min(args.num_visuals, len(scored_rows))]

    font = load_font(18)
    label_font = load_font(12)
    saved_images: List[str] = []
    contact_panels: List[Image.Image] = []
    for index, (_, _, row) in enumerate(top_rows, start=1):
        image_path = to_local_path(row["image_path"])
        if image_path is None or not image_path.exists():
            continue
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        pred_points = parse_points(row["pred_keypoints"])
        baseline_points = parse_points(row["baseline_restored_keypoints"])
        gated_points = parse_points(row["gated_restored_keypoints"])
        gt_points = parse_points(row["gt_keypoints"])
        pred_err = mean_point_error(pred_points, gt_points)
        baseline_err = mean_point_error(baseline_points, gt_points)
        gated_err = mean_point_error(gated_points, gt_points)

        panels = [
            make_gt_panel(image, "GT", gt_points, (255, 255, 255), font, label_font, draw_labels=not args.hide_keypoint_labels, draw_panel_text=not args.hide_panel_text),
            make_panel(image, "Input", f"MAE {pred_err:.2f}px", pred_points, PRED_COLOR, gt_points, font, label_font, draw_labels=not args.hide_keypoint_labels, draw_panel_text=not args.hide_panel_text),
            make_panel(image, "Baseline AE", f"MAE {baseline_err:.2f}px", baseline_points, BASELINE_COLOR, gt_points, font, label_font, draw_labels=not args.hide_keypoint_labels, draw_panel_text=not args.hide_panel_text),
            make_panel(image, "CLIP-Gated AE", f"MAE {gated_err:.2f}px", gated_points, GATED_COLOR, gt_points, font, label_font, draw_labels=not args.hide_keypoint_labels, draw_panel_text=not args.hide_panel_text),
        ]
        combined = stack_panels(panels)
        output_path = args.output_dir / f"{index:03d}__{row['record_id']}"
        combined.save(output_path)
        saved_images.append(str(output_path))

        thumb = combined.copy()
        thumb.thumbnail((1800, 360))
        contact_panels.append(thumb)

    if contact_panels:
        gap = 8
        columns = 2
        rows = math.ceil(len(contact_panels) / columns)
        cell_w = max(image.width for image in contact_panels)
        cell_h = max(image.height for image in contact_panels)
        sheet = Image.new("RGB", (columns * cell_w + (columns - 1) * gap, rows * cell_h + (rows - 1) * gap), (18, 18, 18))
        for idx, image in enumerate(contact_panels):
            row = idx // columns
            col = idx % columns
            x = col * (cell_w + gap)
            y = row * (cell_h + gap)
            sheet.paste(image, (x, y))
        sheet_path = args.output_dir / "contact_sheet.jpg"
        sheet.save(sheet_path, quality=90)
    else:
        sheet_path = None

    manifest = {
        "summary_json": str(args.output_dir / "summary.json"),
        "selection_mode": args.selection_mode,
        "saved_count": len(saved_images),
        "first_outputs": saved_images[:10],
        "contact_sheet": str(sheet_path) if sheet_path is not None else None,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
