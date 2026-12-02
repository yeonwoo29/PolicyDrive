#!/usr/bin/env python3
"""Build AE labels and occlusion cues from detector-cropped CarFusion annotations.

The script reads 2ddet detector-crop COCO keypoint annotations, converts
CarFusion keypoint order to the autoencoder semantic order, writes a JSONL that
the CLIP-gated autoencoder trainer can consume, and saves a small visual audit
set. It does not run the keypoint detector; predicted keypoints must be merged
separately if detector-output keypoints are required as AE input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Sequence

from PIL import Image, ImageDraw, ImageFont


CARFUSION_KEYPOINT_NAMES = [
    "rear_left_wheel",
    "rear_right_wheel",
    "front_left_wheel",
    "front_right_wheel",
    "rear_left_light",
    "rear_right_light",
    "front_left_light",
    "front_right_light",
    "rear_left_roof",
    "rear_right_roof",
    "front_left_roof",
    "front_right_roof",
]

AUTOENCODER_KEYPOINT_NAMES = [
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

REORDER_TO_AUTOENCODER = [10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1]

EDGE_INDEX_PAIRS = [
    (0, 1), (0, 2), (1, 3), (2, 3),
    (4, 5), (4, 6), (5, 7), (6, 7),
    (8, 9), (8, 10), (9, 11), (10, 11),
    (0, 4), (1, 5), (2, 6), (3, 7),
    (4, 8), (5, 9), (6, 10), (7, 11),
]

VISIBLE_COLOR = (35, 210, 80)
OCCLUDED_COLOR = (245, 65, 65)
INVALID_COLOR = (140, 140, 140)
BBOX_COLOR = (255, 220, 0)
TEXT_COLOR = (255, 255, 255)
TEXT_BG = (0, 0, 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ann-dir",
        type=Path,
        default=Path(r"C:\workspace\keypoint\annotations\carfusion_nusc_bbox_to_kp_full_continue_20260509"),
    )
    parser.add_argument(
        "--crop-root",
        type=Path,
        default=Path(r"D:\data\carfusion_detector_crops\carfusion_nusc_bbox_to_kp_full_continue_20260509\images"),
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\carfusion_detector_crop_occlusion_ae_labels\pairs_occlusion_labels.jsonl"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\carfusion_detector_crop_occlusion_ae_labels\summary.json"),
    )
    parser.add_argument(
        "--viz-dir",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\carfusion_detector_crop_occlusion_ae_labels\train_label_viz_100"),
    )
    parser.add_argument("--viz-count", type=int, default=100)
    parser.add_argument("--skip-invalid-keypoints", action="store_true", help="Skip records with any keypoint visibility value 0.")
    return parser.parse_args()


def to_local_path(path_value: str | Path) -> Path:
    raw = str(path_value)
    if raw.startswith("/mnt/"):
        parts = PurePosixPath(raw).parts
        if len(parts) > 3:
            return Path(parts[2].upper() + ":\\", *parts[3:])
    return Path(raw)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def points_from_flat(flat: Sequence[float]) -> tuple[List[List[float]], List[int]]:
    points: List[List[float]] = []
    visibility: List[int] = []
    for idx in range(0, len(flat), 3):
        points.append([float(flat[idx]), float(flat[idx + 1])])
        visibility.append(int(flat[idx + 2]))
    return points, visibility


def reorder(values: Sequence[Any]) -> List[Any]:
    return [values[index] for index in REORDER_TO_AUTOENCODER]


def named_points(points: Sequence[Sequence[float]]) -> Dict[str, List[float]]:
    return {
        name: [round(float(point[0]), 4), round(float(point[1]), 4)]
        for name, point in zip(AUTOENCODER_KEYPOINT_NAMES, points)
    }


def named_visibility(visibility: Sequence[int]) -> Dict[str, int]:
    return {name: int(value) for name, value in zip(AUTOENCODER_KEYPOINT_NAMES, visibility)}


def occlusion_from_visibility(visibility: Sequence[int]) -> Dict[str, float]:
    # CarFusion visibility is mapped to COCO-like values: 2 visible, 1 labeled but occluded, 0 invalid.
    cue = {name: (1.0 if int(vis) == 1 else 0.0) for name, vis in zip(AUTOENCODER_KEYPOINT_NAMES, visibility)}
    cue["No occlusion"] = 1.0 if all(value <= 0.0 for value in cue.values()) else 0.0
    return cue


def record_id_from_path(path: str) -> str:
    return path.replace("\\", "/").replace("/", "__")


def annotation_records(ann_dir: Path, crop_root: Path, split: str) -> Iterable[Dict[str, Any]]:
    coco_path = ann_dir / f"carfusion_kpbox_crop_hp_{split}.json"
    manifest_path = ann_dir / f"carfusion_detector_crop_manifest_{split}.json"
    coco = load_json(coco_path)
    manifest_rows = load_json(manifest_path)

    images_by_id = {int(image["id"]): image for image in coco.get("images", [])}
    manifest_by_rel = {row["crop_image_relpath"].replace("\\", "/"): row for row in manifest_rows}

    for ann in coco.get("annotations", []):
        image = images_by_id.get(int(ann["image_id"]))
        if image is None:
            continue
        relpath = str(image["file_name"]).replace("\\", "/")
        manifest = manifest_by_rel.get(relpath, {})
        points_cf, vis_cf = points_from_flat(ann.get("keypoints", []))
        points = reorder(points_cf)
        visibility = reorder(vis_cf)
        crop_path = to_local_path(manifest.get("crop_image_path", "")) if manifest.get("crop_image_path") else crop_root / relpath
        yield {
            "record_id": record_id_from_path(relpath),
            "relative_path": relpath,
            "image_path": str(crop_path),
            "source_image_path": str(to_local_path(manifest["source_image_path"])) if manifest.get("source_image_path") else None,
            "image_size": {"width": int(image["width"]), "height": int(image["height"])},
            "split": split,
            "gt_keypoints": named_points(points),
            "gt_visibility": named_visibility(visibility),
            "occlusion_cue": occlusion_from_visibility(visibility),
            "occlusion_target": {name: float(value) for name, value in occlusion_from_visibility(visibility).items() if name != "No occlusion"},
            "detector_bbox_xyxy": manifest.get("detector_bbox_xyxy"),
            "selected_bbox_xyxy": manifest.get("selected_bbox_xyxy"),
            "expand_bbox_xyxy": manifest.get("expand_bbox_xyxy"),
            "crop_bbox_xywh": ann.get("bbox"),
            "score": manifest.get("score"),
            "matched_iou": manifest.get("matched_iou"),
            "crop_source": manifest.get("crop_source"),
            "instance_id": manifest.get("instance_id"),
        }


def draw_label(record: Dict[str, Any], output_path: Path) -> bool:
    image_path = Path(record["image_path"])
    if not image_path.exists():
        return False
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    bbox = record.get("crop_bbox_xywh")
    if bbox and len(bbox) == 4:
        x, y, w, h = [float(v) for v in bbox]
        draw.rectangle([x, y, x + w, y + h], outline=BBOX_COLOR, width=2)

    points = record["gt_keypoints"]
    visibility = record["gt_visibility"]
    point_list = [points[name] for name in AUTOENCODER_KEYPOINT_NAMES]
    vis_list = [int(visibility[name]) for name in AUTOENCODER_KEYPOINT_NAMES]

    for a, b in EDGE_INDEX_PAIRS:
        if vis_list[a] > 0 and vis_list[b] > 0:
            draw.line([tuple(point_list[a]), tuple(point_list[b])], fill=(80, 160, 255), width=2)

    for index, name in enumerate(AUTOENCODER_KEYPOINT_NAMES):
        x, y = point_list[index]
        vis = vis_list[index]
        color = VISIBLE_COLOR if vis == 2 else OCCLUDED_COLOR if vis == 1 else INVALID_COLOR
        r = 4
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(0, 0, 0))
        label = name.split("-")[0][0] + name.split("-")[1][0] + name.split("-")[-1][0]
        draw.text((x + 5, y - 5), label, fill=color, font=font)

    occ_count = sum(1 for value in vis_list if value == 1)
    caption = f"{record['record_id']}  visible={sum(1 for value in vis_list if value == 2)} occluded={occ_count}"
    draw.rectangle([0, 0, min(image.width, 900), 16], fill=TEXT_BG)
    draw.text((3, 2), caption, fill=TEXT_COLOR, font=font)
    ensure_parent(output_path)
    image.save(output_path, quality=92)
    return True


def main() -> None:
    args = parse_args()
    ann_dir = to_local_path(args.ann_dir)
    crop_root = to_local_path(args.crop_root)
    output_jsonl = to_local_path(args.output_jsonl)
    summary_json = to_local_path(args.summary_json)
    viz_dir = ensure_dir(to_local_path(args.viz_dir))

    ensure_parent(output_jsonl)
    records_written = 0
    skipped_invalid = 0
    split_counts: Dict[str, int] = {}
    source_counts: Dict[str, int] = {}
    occluded_point_count = 0
    total_point_count = 0
    visualized = 0

    with output_jsonl.open("w", encoding="utf-8") as handle:
        for split in ("train", "val"):
            split_counts[split] = 0
            for record in annotation_records(ann_dir, crop_root, split):
                visibility_values = list(record["gt_visibility"].values())
                if args.skip_invalid_keypoints and any(value <= 0 for value in visibility_values):
                    skipped_invalid += 1
                    continue

                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                records_written += 1
                split_counts[split] += 1
                crop_source = str(record.get("crop_source") or "unknown")
                source_counts[crop_source] = source_counts.get(crop_source, 0) + 1
                occluded_point_count += sum(1 for value in visibility_values if value == 1)
                total_point_count += len(visibility_values)

                if split == "train" and visualized < args.viz_count:
                    out_path = viz_dir / f"{visualized + 1:03d}__{record['record_id']}.jpg"
                    if draw_label(record, out_path):
                        visualized += 1

    summary = {
        "ann_dir": str(ann_dir),
        "crop_root": str(crop_root),
        "output_jsonl": str(output_jsonl),
        "viz_dir": str(viz_dir),
        "records_written": records_written,
        "skipped_invalid": skipped_invalid,
        "split_counts": split_counts,
        "crop_source_counts": source_counts,
        "occluded_keypoints": occluded_point_count,
        "total_keypoints": total_point_count,
        "occluded_ratio": occluded_point_count / max(total_point_count, 1),
        "visualized": visualized,
        "note": "This JSONL contains GT keypoints and occlusion labels. It does not contain keypoint-detector predictions.",
    }
    ensure_parent(summary_json)
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
