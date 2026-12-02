#!/usr/bin/env python3
"""Generate full-dataset CLIP-ready keypoint labels for KITTI cars.

This sweep uses every `Car` object in KITTI training/label_2.
Self-hidden filtering is not used. A keypoint is positive when it is:
- occluded by another closer labeled object, or
- clipped out of the image / derived crop box.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

import generate_kitti_template_keypoints as kitti_mod


KEYPOINT_NAMES = list(kitti_mod.KEYPOINT_NAMES)

LABEL_NAME_BY_KEYPOINT = {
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kitti-root",
        type=Path,
        default=Path(r"D:\data\KITTI"),
        help="KITTI root directory containing training/.",
    )
    parser.add_argument(
        "--bbox-margin-ratio",
        type=float,
        default=0.2,
        help="Extra crop margin applied around the label bbox.",
    )
    parser.add_argument(
        "--depth-margin",
        type=float,
        default=0.5,
        help="Required depth gap in meters for an occluder to be considered closer.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Deterministic validation split ratio.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\kitti_clip_keypoint_visibility_full.jsonl"),
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\kitti_clip_keypoint_visibility_full.summary.json"),
        help="Output summary JSON path.",
    )
    return parser.parse_args()


def round_list(values: Optional[Sequence[float]], ndigits: int = 4) -> Optional[List[float]]:
    if values is None:
        return None
    return [round(float(v), ndigits) for v in values]


def assign_split(record_id: str, val_ratio: float) -> str:
    digest = hashlib.md5(f"kitti:{record_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], byteorder="big", signed=False) / float(2**32)
    return "val" if bucket < val_ratio else "train"


def keypoint_label_name(keypoint_name: str) -> str:
    return LABEL_NAME_BY_KEYPOINT[keypoint_name]


def build_label_fields(status_by_name: Dict[str, dict]) -> Tuple[Dict[str, int], Dict[str, int], List[str]]:
    label_targets = {name: 0 for name in LABEL_NAMES}
    label_mask = {name: 1 for name in LABEL_NAMES}
    active_labels: List[str] = []

    any_positive = False
    for keypoint_name in KEYPOINT_NAMES:
        label_name = keypoint_label_name(keypoint_name)
        status = status_by_name[keypoint_name]
        label_targets[label_name] = int(status["blocked"])
        if status["blocked"]:
            active_labels.append(label_name)
            any_positive = True

    label_targets["no_occlusion"] = 0 if any_positive else 1
    if not any_positive:
        active_labels.append("no_occlusion")
    return label_targets, label_mask, active_labels


def expand_bbox_xyxy(box_xyxy: Sequence[float], image_size: Tuple[int, int], margin_ratio: float) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    margin_x = width * margin_ratio
    margin_y = height * margin_ratio
    image_w, image_h = image_size
    return [
        max(0.0, x1 - margin_x),
        max(0.0, y1 - margin_y),
        min(float(image_w), x2 + margin_x),
        min(float(image_h), y2 + margin_y),
    ]


def clip_point_to_crop(point_xy: Sequence[float], crop_box: Sequence[float]) -> List[float]:
    crop_w = float(crop_box[2]) - float(crop_box[0])
    crop_h = float(crop_box[3]) - float(crop_box[1])
    x = float(point_xy[0])
    y = float(point_xy[1])
    return [min(max(x, 0.0), crop_w), min(max(y, 0.0), crop_h)]


def point_in_box(point_xy: Sequence[float], box_xyxy: Sequence[float]) -> bool:
    x, y = float(point_xy[0]), float(point_xy[1])
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    return x1 <= x <= x2 and y1 <= y <= y2


def bbox_intersection_over_target(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    intersection = (ix2 - ix1) * (iy2 - iy1)
    target_area = max((ax2 - ax1) * (ay2 - ay1), 1e-6)
    return float(intersection / target_area)


def parse_all_kitti_label_lines(path: Path) -> List[dict]:
    labels: List[dict] = []
    for line_index, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not raw_line.strip():
            continue
        parts = raw_line.split()
        labels.append(
            {
                "line_index": line_index,
                "class_name": parts[0],
                "truncation": float(parts[1]),
                "occlusion": int(float(parts[2])),
                "alpha": float(parts[3]),
                "bbox_xyxy": [float(v) for v in parts[4:8]],
                "height": float(parts[8]),
                "width": float(parts[9]),
                "length": float(parts[10]),
                "location_bottom_camera": [float(v) for v in parts[11:14]],
                "rotation_y": float(parts[14]),
            }
        )
    return labels


def kitti_box_near_depth(label: dict) -> float:
    corners_local = kitti_mod.build_box_corners_local(label["height"], label["width"], label["length"])
    corners_camera = kitti_mod.camera_centered_box_transform(
        corners_local,
        label["location_bottom_camera"],
        label["height"],
        label["rotation_y"],
    )
    valid_depths = corners_camera[:, 2][corners_camera[:, 2] > 1e-6]
    if valid_depths.size == 0:
        return float("inf")
    return float(valid_depths.min())


def iter_kitti_scenes(kitti_root: Path) -> Iterable[Tuple[str, Tuple[int, int], List[dict]]]:
    label_dir = kitti_root / "training" / "label_2"
    image_dir = kitti_root / "training" / "image_2"
    for label_path in sorted(label_dir.glob("*.txt")):
        sample_token = label_path.stem
        image_path = image_dir / f"{sample_token}.png"
        with Image.open(image_path) as image:
            image_size = image.size
        labels = parse_all_kitti_label_lines(label_path)
        for label in labels:
            label["depth_near"] = kitti_box_near_depth(label)
        yield sample_token, image_size, labels


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)

    image_dir = args.kitti_root / "training" / "image_2"
    calib_dir = args.kitti_root / "training" / "calib"

    output_records: List[dict] = []
    positive_counts = Counter()
    truncated_counts = Counter()
    occluded_counts = Counter()
    split_counts = Counter()

    print("[1/3] Sweeping full KITTI training set")
    index = 0
    for sample_token, image_size, labels in iter_kitti_scenes(args.kitti_root):
        calib_path = calib_dir / f"{sample_token}.txt"
        P2 = kitti_mod.parse_kitti_calib(calib_path)["P2"].reshape(3, 4)
        for label in labels:
            if label["class_name"] != "Car":
                continue
            index += 1

            crop_box = expand_bbox_xyxy(label["bbox_xyxy"], image_size, args.bbox_margin_ratio)
            keypoints_local = kitti_mod.build_template_points_local(
                height=label["height"],
                width=label["width"],
                length=label["length"],
            )
            keypoints_camera = kitti_mod.camera_centered_box_transform(
                points_local=keypoints_local,
                location_bottom_camera=label["location_bottom_camera"],
                height=label["height"],
                rotation_y_value=label["rotation_y"],
            )
            keypoints_xy, keypoint_depths = kitti_mod.project_points(P2, keypoints_camera)

            target_bbox = label["bbox_xyxy"]
            candidate_occluders: List[dict] = []
            candidate_boxes: List[dict] = []
            for candidate in labels:
                if candidate["line_index"] == label["line_index"]:
                    continue
                if candidate["class_name"] == "DontCare":
                    continue
                overlap = bbox_intersection_over_target(target_bbox, candidate["bbox_xyxy"])
                if overlap <= 0.0:
                    continue
                depth_near = float(candidate["depth_near"])
                candidate_info = {
                    "annotation_token": f"{sample_token}_{candidate['line_index']:03d}",
                    "category_name": candidate["class_name"],
                    "bbox_xyxy": round_list(candidate["bbox_xyxy"], 2),
                    "depth_near": round(depth_near, 4) if math.isfinite(depth_near) else None,
                    "intersection_over_target_area": round(overlap, 4),
                }
                candidate_occluders.append(candidate_info)
                candidate_boxes.append(
                    {
                        "annotation_token": candidate_info["annotation_token"],
                        "category_name": candidate["class_name"],
                        "bbox_xyxy": candidate["bbox_xyxy"],
                        "depth_near": depth_near,
                    }
                )

            status_by_name: Dict[str, dict] = {}
            for keypoint_name, point_xy, depth in zip(KEYPOINT_NAMES, keypoints_xy, keypoint_depths):
                image_point = None
                crop_point = None
                viz_point = None
                blocked = 0
                occluded_by_other = 0
                truncated = 0
                status = "negative"
                reason = "visible"
                occ_token = None
                occ_category = None

                if not math.isfinite(float(depth)) or float(depth) <= 1e-6:
                    blocked = 1
                    truncated = 1
                    status = "positive"
                    reason = "projection_invalid"
                elif not math.isfinite(float(point_xy[0])) or not math.isfinite(float(point_xy[1])):
                    blocked = 1
                    truncated = 1
                    status = "positive"
                    reason = "projection_invalid"
                else:
                    image_point = [float(point_xy[0]), float(point_xy[1])]
                    crop_point = [float(point_xy[0] - crop_box[0]), float(point_xy[1] - crop_box[1])]
                    inside_image = 0.0 <= image_point[0] <= image_size[0] and 0.0 <= image_point[1] <= image_size[1]
                    inside_crop = (
                        0.0 <= crop_point[0] <= (crop_box[2] - crop_box[0])
                        and 0.0 <= crop_point[1] <= (crop_box[3] - crop_box[1])
                    )
                    if not inside_image:
                        blocked = 1
                        truncated = 1
                        status = "positive"
                        reason = "outside_image"
                    elif not inside_crop:
                        blocked = 1
                        truncated = 1
                        status = "positive"
                        reason = "outside_crop"
                    else:
                        best_candidate = None
                        best_depth = float("inf")
                        for candidate in candidate_boxes:
                            if not math.isfinite(candidate["depth_near"]):
                                continue
                            if candidate["depth_near"] + args.depth_margin >= float(depth):
                                continue
                            if not point_in_box(image_point, candidate["bbox_xyxy"]):
                                continue
                            if candidate["depth_near"] < best_depth:
                                best_candidate = candidate
                                best_depth = candidate["depth_near"]

                        if best_candidate is not None:
                            blocked = 1
                            occluded_by_other = 1
                            status = "positive"
                            reason = "covered_by_closer_object"
                            occ_token = best_candidate["annotation_token"]
                            occ_category = best_candidate["category_name"]

                if crop_point is not None:
                    crop_inside = (
                        0.0 <= crop_point[0] <= (crop_box[2] - crop_box[0])
                        and 0.0 <= crop_point[1] <= (crop_box[3] - crop_box[1])
                    )
                    viz_point = crop_point if crop_inside else clip_point_to_crop(crop_point, crop_box)

                status_by_name[keypoint_name] = {
                    "status": status,
                    "reason": reason,
                    "label_mask": 1,
                    "blocked": int(blocked),
                    "occluded_by_other": int(occluded_by_other),
                    "truncated": int(truncated),
                    "image_point_xy": round_list(image_point, 3),
                    "crop_point_xy": round_list(crop_point, 3),
                    "viz_point_xy": round_list(viz_point, 3),
                    "depth_meters": None if not math.isfinite(float(depth)) else round(float(depth), 4),
                    "occluder_annotation_token": occ_token,
                    "occluder_category_name": occ_category,
                }

            label_targets, label_mask, active_labels = build_label_fields(status_by_name)
            record_id = f"kitti::{sample_token}_{label['line_index']:03d}"
            split = assign_split(record_id, args.val_ratio)
            split_counts[split] += 1

            record = {
                "dataset": "kitti",
                "record_id": record_id,
                "crop_path": None,
                "original_image_path": str(image_dir / f"{sample_token}.png"),
                "sample_token": sample_token,
                "sample_annotation_token": f"{sample_token}_{label['line_index']:03d}",
                "target_annotation_token": f"{sample_token}_{label['line_index']:03d}",
                "camera_name": "image_2",
                "category_name": "Car",
                "crop_box_xyxy_in_original": round_list(crop_box, 2),
                "target_bbox_xyxy_in_original": round_list(label["bbox_xyxy"], 2),
                "keypoint_status": status_by_name,
                "candidate_occluders": candidate_occluders,
                "candidate_occluder_count": len(candidate_occluders),
                "label_targets": label_targets,
                "label_mask": label_mask,
                "active_labels": active_labels,
                "ignored_labels": [],
                "split": split,
                "truncation": float(label["truncation"]),
                "occlusion": int(label["occlusion"]),
            }
            output_records.append(record)

            for keypoint_name in KEYPOINT_NAMES:
                label_name = keypoint_label_name(keypoint_name)
                status = status_by_name[keypoint_name]
                if status["blocked"]:
                    positive_counts[label_name] += 1
                if status["occluded_by_other"]:
                    occluded_counts[label_name] += 1
                if status["truncated"]:
                    truncated_counts[label_name] += 1

            if index % 1000 == 0:
                print(f"  processed {index} car objects")

    print("[2/3] Writing JSONL")
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for record in output_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("[3/3] Writing summary")
    summary = {
        "annotation_version": "kitti_clip_keypoint_visibility_full_v2_with_occ",
        "label_semantics": "Positive means the keypoint is occluded by a closer labeled object or clipped out of the image / derived crop. Self-hidden filtering is not used.",
        "kitti_root": str(args.kitti_root),
        "bbox_margin_ratio": args.bbox_margin_ratio,
        "depth_margin_m": args.depth_margin,
        "record_count": len(output_records),
        "split_counts": dict(split_counts),
        "positive_counts": dict(positive_counts),
        "occluded_counts": dict(occluded_counts),
        "truncated_counts": dict(truncated_counts),
        "output_jsonl": str(args.output_jsonl),
    }
    args.output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {len(output_records)} KITTI records to {args.output_jsonl}")
    print(f"Wrote summary to {args.output_summary}")


if __name__ == "__main__":
    main()
