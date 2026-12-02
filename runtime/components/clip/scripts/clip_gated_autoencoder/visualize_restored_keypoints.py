#!/usr/bin/env python3
"""Visualize input, restored, and GT vehicle keypoints from AE JSONL."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Sequence, Tuple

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

ABBREVIATIONS = {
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

EDGE_INDEX_PAIRS = [
    (0, 1), (0, 2), (1, 3), (2, 3),
    (4, 5), (4, 6), (5, 7), (6, 7),
    (8, 9), (8, 10), (9, 11), (10, 11),
    (0, 4), (1, 5), (2, 6), (3, 7),
    (4, 8), (5, 9), (6, 10), (7, 11),
]

GT_VISIBLE = (35, 210, 80)
GT_OCCLUDED = (245, 65, 65)
INPUT_COLOR = (255, 155, 0)
RESTORED_COLOR = (80, 170, 255)
EDGE_COLOR = (235, 235, 235)
TEXT_COLOR = (255, 255, 255)
TEXT_BG = (0, 0, 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-visuals", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--selection-mode", choices=["random", "best_improvement", "worst_improvement"], default="random")
    parser.add_argument("--hide-labels", action="store_true")
    return parser.parse_args()


def to_local_path(path_value: str | None) -> Path | None:
    if not path_value:
        return None
    if path_value.startswith("/mnt/") and len(path_value) > 6:
        parts = PurePosixPath(path_value).parts
        return Path(parts[2].upper() + ":\\", *parts[3:])
    if re.match(r"^[A-Za-z]:[\\/]", path_value):
        return Path(path_value)
    return Path(path_value)


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def parse_points(raw_value: Any) -> List[Tuple[float, float]]:
    if isinstance(raw_value, dict):
        return [(float(raw_value[name][0]), float(raw_value[name][1])) for name in KEYPOINT_NAMES]
    if isinstance(raw_value, list) and len(raw_value) == len(KEYPOINT_NAMES):
        return [(float(point[0]), float(point[1])) for point in raw_value]
    raise TypeError(f"Unsupported point format: {type(raw_value).__name__}")


def parse_visibility(raw_value: Any | None) -> List[int]:
    if isinstance(raw_value, dict):
        return [int(raw_value.get(name, 2)) for name in KEYPOINT_NAMES]
    return [2] * len(KEYPOINT_NAMES)


def mean_error(points: Sequence[Tuple[float, float]], gt: Sequence[Tuple[float, float]]) -> float:
    return sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(points, gt)) / max(len(gt), 1)


def load_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_label(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, font: ImageFont.ImageFont, fill=TEXT_COLOR) -> None:
    bbox = draw.textbbox(xy, text, font=font)
    draw.rectangle((bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2), fill=TEXT_BG)
    draw.text(xy, text, font=font, fill=fill)


def draw_edges(draw: ImageDraw.ImageDraw, points: Sequence[Tuple[float, float]]) -> None:
    for start, end in EDGE_INDEX_PAIRS:
        draw.line((points[start][0], points[start][1], points[end][0], points[end][1]), fill=EDGE_COLOR, width=2)


def draw_points(
    draw: ImageDraw.ImageDraw,
    points: Sequence[Tuple[float, float]],
    font: ImageFont.ImageFont,
    color: Tuple[int, int, int],
    visibility: Sequence[int] | None,
    hide_labels: bool,
) -> None:
    for name, point, vis in zip(KEYPOINT_NAMES, points, visibility or [2] * len(points)):
        point_color = GT_VISIBLE if visibility is not None and vis == 2 else GT_OCCLUDED if visibility is not None and vis == 1 else color
        x, y = point
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=point_color, outline=(0, 0, 0))
        if not hide_labels:
            draw_label(draw, (int(x + 5), int(y - 10)), ABBREVIATIONS[name], font, fill=point_color)


def make_panel(
    image: Image.Image,
    title: str,
    points: Sequence[Tuple[float, float]],
    gt_points: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int],
    font: ImageFont.ImageFont,
    label_font: ImageFont.ImageFont,
    hide_labels: bool,
    visibility: Sequence[int] | None = None,
) -> Image.Image:
    panel = image.copy().convert("RGB")
    draw = ImageDraw.Draw(panel)
    draw_edges(draw, points)
    draw_points(draw, points, label_font, color, visibility, hide_labels)
    draw_label(draw, (8, 8), title, font, fill=color)
    draw_label(draw, (8, 34), f"MAE {mean_error(points, gt_points):.2f}px", font, fill=color)
    draw.rectangle((0, 0, panel.width - 1, panel.height - 1), outline=color, width=3)
    return panel


def stack_panels(panels: Sequence[Image.Image], gap: int = 8) -> Image.Image:
    width = sum(panel.width for panel in panels) + gap * (len(panels) - 1)
    height = max(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), (24, 24, 24))
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width + gap
    return canvas


def main() -> None:
    args = parse_args()
    records = [
        record
        for record in read_jsonl(args.jsonl)
        if record.get("split") == args.split and "restored_keypoints" in record and "pred_keypoints" in record
    ]
    scored = []
    for record in records:
        pred = parse_points(record["pred_keypoints"])
        restored = parse_points(record["restored_keypoints"])
        gt = parse_points(record["gt_keypoints"])
        scored.append((mean_error(pred, gt) - mean_error(restored, gt), record))

    if args.selection_mode == "best_improvement":
        scored.sort(key=lambda item: item[0], reverse=True)
    elif args.selection_mode == "worst_improvement":
        scored.sort(key=lambda item: item[0])
    else:
        random.Random(args.seed).shuffle(scored)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    font = load_font(16)
    label_font = load_font(10)
    saved = []
    metric_input = []
    metric_restored = []

    for index, (_, record) in enumerate(scored[: args.num_visuals], start=1):
        image_path = to_local_path(record.get("image_path"))
        if image_path is None or not image_path.exists():
            continue
        image = Image.open(image_path).convert("RGB")
        gt = parse_points(record["gt_keypoints"])
        pred = parse_points(record["pred_keypoints"])
        restored = parse_points(record["restored_keypoints"])
        visibility = parse_visibility(record.get("gt_visibility"))
        metric_input.append(mean_error(pred, gt))
        metric_restored.append(mean_error(restored, gt))
        panels = [
            make_panel(image, "GT green=visible red=occluded", gt, gt, GT_VISIBLE, font, label_font, args.hide_labels, visibility),
            make_panel(image, "Input keypoints", pred, gt, INPUT_COLOR, font, label_font, args.hide_labels),
            make_panel(image, "Restored keypoints", restored, gt, RESTORED_COLOR, font, label_font, args.hide_labels),
        ]
        combined = stack_panels(panels)
        out_path = args.output_dir / f"{index:03d}__{record['record_id']}.jpg"
        combined.save(out_path, quality=92)
        saved.append(str(out_path))

    summary = {
        "jsonl": str(args.jsonl),
        "split": args.split,
        "selection_mode": args.selection_mode,
        "available_records": len(records),
        "saved_count": len(saved),
        "input_mae_px_visualized": sum(metric_input) / max(len(metric_input), 1),
        "restored_mae_px_visualized": sum(metric_restored) / max(len(metric_restored), 1),
        "improvement_px_visualized": (sum(metric_input) - sum(metric_restored)) / max(len(metric_input), 1),
        "first_outputs": saved[:10],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
