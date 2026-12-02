#!/usr/bin/env python3
"""Compare no-CLIP and CLIP-gated AE keypoint restoration on the same crops."""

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

OCCLUDED_COLOR = (235, 45, 45)
VISIBLE_COLOR = (35, 110, 245)
EDGE_COLOR = (235, 235, 235)
INPUT_BORDER = (255, 160, 0)
NO_CLIP_BORDER = (40, 185, 255)
CLIP_BORDER = (235, 45, 45)
GT_BORDER = (55, 220, 105)
TEXT_COLOR = (255, 255, 255)
TEXT_BG = (0, 0, 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-clip-jsonl", type=Path, required=True)
    parser.add_argument("--clip-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-visuals", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--selection-mode",
        choices=["random", "clip_better", "no_clip_better", "largest_gap"],
        default="random",
    )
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


def load_by_record_id(path: Path) -> Dict[str, Dict[str, Any]]:
    return {str(record["record_id"]): record for record in read_jsonl(path)}


def parse_points(raw_value: Any) -> List[Tuple[float, float]]:
    if isinstance(raw_value, dict):
        return [(float(raw_value[name][0]), float(raw_value[name][1])) for name in KEYPOINT_NAMES]
    if isinstance(raw_value, list) and len(raw_value) == len(KEYPOINT_NAMES):
        return [(float(point[0]), float(point[1])) for point in raw_value]
    raise TypeError(f"Unsupported point format: {type(raw_value).__name__}")


def parse_clip_occlusion(raw_value: Any | None) -> List[bool]:
    if isinstance(raw_value, dict):
        return [float(raw_value.get(name, 0.0)) >= 0.5 for name in KEYPOINT_NAMES]
    if isinstance(raw_value, list) and len(raw_value) >= len(KEYPOINT_NAMES):
        return [float(value) >= 0.5 for value in raw_value[: len(KEYPOINT_NAMES)]]
    return [False] * len(KEYPOINT_NAMES)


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
    clip_occluded: Sequence[bool],
    font: ImageFont.ImageFont,
    hide_labels: bool,
) -> None:
    for name, point, is_occluded in zip(KEYPOINT_NAMES, points, clip_occluded):
        color = OCCLUDED_COLOR if is_occluded else VISIBLE_COLOR
        x, y = point
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline=(0, 0, 0), width=2)
        if not hide_labels:
            draw_label(draw, (int(x + 6), int(y - 10)), ABBREVIATIONS[name], font, fill=color)


def make_panel(
    image: Image.Image,
    title: str,
    points: Sequence[Tuple[float, float]],
    gt_points: Sequence[Tuple[float, float]],
    clip_occluded: Sequence[bool],
    border_color: Tuple[int, int, int],
    font: ImageFont.ImageFont,
    label_font: ImageFont.ImageFont,
    hide_labels: bool,
) -> Image.Image:
    panel = image.copy().convert("RGB")
    draw = ImageDraw.Draw(panel)
    draw_edges(draw, points)
    draw_points(draw, points, clip_occluded, label_font, hide_labels)
    draw_label(draw, (8, 8), title, font, fill=border_color)
    draw_label(draw, (8, 34), f"MAE {mean_error(points, gt_points):.2f}px", font, fill=border_color)
    draw.rectangle((0, 0, panel.width - 1, panel.height - 1), outline=border_color, width=3)
    return panel


def stack_panels(panels: Sequence[Image.Image], header: Image.Image, gap: int = 8) -> Image.Image:
    width = sum(panel.width for panel in panels) + gap * (len(panels) - 1)
    height = header.height + gap + max(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), (24, 24, 24))
    canvas.paste(header, (0, 0))
    x = 0
    y = header.height + gap
    for panel in panels:
        canvas.paste(panel, (x, y))
        x += panel.width + gap
    return canvas


def make_header(width: int, rows: Sequence[Tuple[str, Tuple[int, int, int]]], font: ImageFont.ImageFont) -> Image.Image:
    line_height = 22
    header = Image.new("RGB", (width, 12 + line_height * len(rows)), (18, 18, 18))
    draw = ImageDraw.Draw(header)
    y = 6
    for text, color in rows:
        draw.text((8, y), text, font=font, fill=color)
        y += line_height
    return header


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:180]


def main() -> None:
    args = parse_args()
    no_clip_records = load_by_record_id(args.no_clip_jsonl)
    clip_records = load_by_record_id(args.clip_jsonl)

    pairs = []
    for record_id, clip_record in clip_records.items():
        if record_id not in no_clip_records or clip_record.get("split") != args.split:
            continue
        no_clip_record = no_clip_records[record_id]
        required = ("pred_keypoints", "gt_keypoints", "restored_keypoints")
        if not all(field in clip_record for field in required):
            continue
        if "no_clip_restored_keypoints" not in no_clip_record:
            continue
        gt = parse_points(clip_record["gt_keypoints"])
        pred = parse_points(clip_record["pred_keypoints"])
        clip_restored = parse_points(clip_record["restored_keypoints"])
        no_clip_restored = parse_points(no_clip_record["no_clip_restored_keypoints"])
        input_mae = mean_error(pred, gt)
        no_clip_mae = mean_error(no_clip_restored, gt)
        clip_mae = mean_error(clip_restored, gt)
        pairs.append(
            {
                "record_id": record_id,
                "clip_record": clip_record,
                "gt": gt,
                "pred": pred,
                "no_clip": no_clip_restored,
                "clip": clip_restored,
                "input_mae": input_mae,
                "no_clip_mae": no_clip_mae,
                "clip_mae": clip_mae,
                "gap": no_clip_mae - clip_mae,
            }
        )

    if args.selection_mode == "clip_better":
        pairs.sort(key=lambda item: item["gap"], reverse=True)
    elif args.selection_mode == "no_clip_better":
        pairs.sort(key=lambda item: item["gap"])
    elif args.selection_mode == "largest_gap":
        pairs.sort(key=lambda item: abs(float(item["gap"])), reverse=True)
    else:
        random.Random(args.seed).shuffle(pairs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    font = load_font(16)
    small_font = load_font(12)
    label_font = load_font(10)
    saved: List[str] = []
    metric_rows = []

    for item in pairs:
        image_path = to_local_path(item["clip_record"].get("image_path"))
        if image_path is None or not image_path.exists():
            continue
        image = Image.open(image_path).convert("RGB")
        clip_occluded = parse_clip_occlusion(item["clip_record"].get("occlusion_cue"))
        occluded_count = sum(1 for value in clip_occluded if value)

        panels = [
            make_panel(image, "GT keypoints", item["gt"], item["gt"], clip_occluded, GT_BORDER, font, label_font, args.hide_labels),
            make_panel(image, "Input 2ddet keypoints", item["pred"], item["gt"], clip_occluded, INPUT_BORDER, font, label_font, args.hide_labels),
            make_panel(image, "AE without CLIP cue", item["no_clip"], item["gt"], clip_occluded, NO_CLIP_BORDER, font, label_font, args.hide_labels),
            make_panel(image, "AE with CLIP cue", item["clip"], item["gt"], clip_occluded, CLIP_BORDER, font, label_font, args.hide_labels),
        ]
        header = make_header(
            sum(panel.width for panel in panels) + 8 * (len(panels) - 1),
            [
                ("red point = CLIP cue says occluded, blue point = CLIP cue says not occluded", TEXT_COLOR),
                (
                    f"record_id={item['record_id']}  occluded={occluded_count}/12  "
                    f"input={item['input_mae']:.2f}px  no_clip={item['no_clip_mae']:.2f}px  "
                    f"clip={item['clip_mae']:.2f}px  no_clip_minus_clip={item['gap']:.2f}px",
                    TEXT_COLOR,
                ),
            ],
            small_font,
        )
        combined = stack_panels(panels, header)
        out_path = args.output_dir / f"{len(saved) + 1:03d}__{safe_name(item['record_id'])}.jpg"
        combined.save(out_path, quality=92)
        saved.append(str(out_path))
        metric_rows.append(item)
        if len(saved) >= args.num_visuals:
            break

    summary = {
        "no_clip_jsonl": str(args.no_clip_jsonl),
        "clip_jsonl": str(args.clip_jsonl),
        "split": args.split,
        "selection_mode": args.selection_mode,
        "available_pairs": len(pairs),
        "saved_count": len(saved),
        "color_rule": "red=clip occlusion cue >= 0.5, blue=clip occlusion cue < 0.5",
        "input_mae_px_visualized": sum(float(item["input_mae"]) for item in metric_rows) / max(len(metric_rows), 1),
        "no_clip_mae_px_visualized": sum(float(item["no_clip_mae"]) for item in metric_rows) / max(len(metric_rows), 1),
        "clip_mae_px_visualized": sum(float(item["clip_mae"]) for item in metric_rows) / max(len(metric_rows), 1),
        "no_clip_minus_clip_mae_px_visualized": sum(float(item["gap"]) for item in metric_rows) / max(len(metric_rows), 1),
        "first_outputs": saved[:10],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
