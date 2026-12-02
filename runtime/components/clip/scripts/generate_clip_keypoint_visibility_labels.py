#!/usr/bin/env python3
"""Build CLIP-ready keypoint visibility labels for KITTI and nuScenes crops.

This script combines:
- 100 KITTI car crops from the current template-keypoint projection output
- 1000 nuScenes car crops from the pseudo-occlusion subset output

For each keypoint it writes:
- whether it is occluded by another labeled object,
- whether it is clipped out of the crop/image ("truncated" for crop-view use),
- a merged CLIP target where positive means occluded OR truncated.

Every keypoint receives a label. Self-hidden points are not filtered out.

Visualization uses:
- red: occluded or truncated,
- blue: visible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import generate_kitti_template_keypoints as kitti_mod


KEYPOINT_NAMES = list(kitti_mod.KEYPOINT_NAMES)
KEYPOINT_ABBREVIATIONS = dict(kitti_mod.KEYPOINT_ABBREVIATIONS)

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

# Approximate outward-facing directions in template axes:
# x = vehicle right, y = vehicle up, z = vehicle front.
NORMAL_TEMPLATE = {
    "Wheel-Front-Right": (+1.0, -1.0, +1.0),
    "Wheel-Front-Left": (-1.0, -1.0, +1.0),
    "Wheel-Rear-Right": (+1.0, -1.0, -1.0),
    "Wheel-Rear-Left": (-1.0, -1.0, -1.0),
    "Light-Front-Right": (+1.0, 0.0, +1.0),
    "Light-Front-Left": (-1.0, 0.0, +1.0),
    "Light-Rear-Right": (+1.0, 0.0, -1.0),
    "Light-Rear-Left": (-1.0, 0.0, -1.0),
    "Rooftop-Front-Right": (+1.0, +1.0, +1.0),
    "Rooftop-Front-Left": (-1.0, +1.0, +1.0),
    "Rooftop-Rear-Right": (+1.0, +1.0, -1.0),
    "Rooftop-Rear-Left": (-1.0, +1.0, -1.0),
}

VISIBLE_COLOR = (64, 160, 255)
BLOCKED_COLOR = (255, 64, 64)
TARGET_BBOX_COLOR = (0, 255, 255)
OCCLUDER_COLOR = (255, 170, 0)
TEXT_BG_COLOR = (0, 0, 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kitti-projections-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\kitti_template_keypoints_100_adjusted_wheel110_min150.jsonl"),
        help="KITTI template-keypoint projection JSONL.",
    )
    parser.add_argument(
        "--kitti-manifest",
        type=Path,
        default=Path(r"D:\data\KITTI\exports\vehicle_keypoint_model_sweep_kitti_car_margin20_100\sample_100_manifest.jsonl"),
        help="KITTI crop manifest JSONL.",
    )
    parser.add_argument(
        "--kitti-root",
        type=Path,
        default=Path(r"D:\data\KITTI"),
        help="KITTI root containing training/calib and label_2.",
    )
    parser.add_argument(
        "--nuscenes-occlusion-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\vehicle_keypoint_occlusion_1000.jsonl"),
        help="Existing nuScenes 1000-object pseudo-occlusion JSONL.",
    )
    parser.add_argument(
        "--output-kitti-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\kitti_clip_keypoint_visibility_100.jsonl"),
        help="KITTI CLIP-label JSONL output.",
    )
    parser.add_argument(
        "--output-nuscenes-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\nuscenes_clip_keypoint_visibility_1000.jsonl"),
        help="nuScenes CLIP-label JSONL output.",
    )
    parser.add_argument(
        "--output-combined-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\clip_keypoint_visibility_kitti100_nuscenes1000.jsonl"),
        help="Combined CLIP-label JSONL output.",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\clip_keypoint_visibility_kitti100_nuscenes1000.summary.json"),
        help="Summary JSON output.",
    )
    parser.add_argument(
        "--kitti-viz-dir",
        type=Path,
        default=Path(r"C:\workspace\clip\visualizations\kitti_clip_keypoint_visibility_100_min150"),
        help="Visualization directory for KITTI.",
    )
    parser.add_argument(
        "--nuscenes-viz-dir",
        type=Path,
        default=Path(r"C:\workspace\clip\visualizations\nuscenes_clip_keypoint_visibility_1000_min150"),
        help="Visualization directory for nuScenes.",
    )
    parser.add_argument("--min-viz-width", type=int, default=150)
    parser.add_argument("--min-viz-height", type=int, default=150)
    parser.add_argument("--depth-margin", type=float, default=0.5)
    parser.add_argument("--self-visibility-threshold", type=float, default=0.05)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--max-occluded-fraction",
        type=float,
        default=1.01,
        help="Drop records whose occluded_by_other fraction is >= this threshold. Set >1 to disable.",
    )
    return parser.parse_args()


def round_list(values: Optional[Sequence[float]], ndigits: int = 4) -> Optional[List[float]]:
    if values is None:
        return None
    return [round(float(v), ndigits) for v in values]


def to_local_path(path_value: Optional[str]) -> Optional[Path]:
    if path_value is None:
        return None
    return Path(kitti_mod.to_windows_path(path_value))


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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


def crop_size_from_box(crop_box: Sequence[float]) -> Tuple[int, int]:
    width = max(0.0, float(crop_box[2]) - float(crop_box[0]))
    height = max(0.0, float(crop_box[3]) - float(crop_box[1]))
    return int(round(width)), int(round(height))


def clip_point_to_crop(point_xy: Sequence[float], crop_box: Sequence[float]) -> List[float]:
    crop_w = float(crop_box[2]) - float(crop_box[0])
    crop_h = float(crop_box[3]) - float(crop_box[1])
    x = float(point_xy[0])
    y = float(point_xy[1])
    return [min(max(x, 0.0), crop_w), min(max(y, 0.0), crop_h)]


def template_fallback_point(keypoint_name: str, crop_box: Sequence[float]) -> List[float]:
    crop_w = max(1.0, float(crop_box[2]) - float(crop_box[0]))
    crop_h = max(1.0, float(crop_box[3]) - float(crop_box[1]))
    template_x, template_y, _ = kitti_mod.KP_TEMPLATE[keypoint_name]
    point = [
        (float(template_x) + 0.5) * crop_w,
        (0.5 - float(template_y)) * crop_h,
    ]
    return clip_point_to_crop(point, [0.0, 0.0, crop_w, crop_h])


def assign_split(dataset_name: str, record_id: str, val_ratio: float) -> str:
    digest = hashlib.md5(f"{dataset_name}:{record_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], byteorder="big", signed=False) / float(2**32)
    return "val" if bucket < val_ratio else "train"


def keypoint_label_name(keypoint_name: str) -> str:
    return LABEL_NAME_BY_KEYPOINT[keypoint_name]


def build_label_fields(status_by_name: Dict[str, dict]) -> Tuple[Dict[str, int], Dict[str, int], List[str], List[str]]:
    label_targets = {name: 0 for name in LABEL_NAMES}
    label_mask = {name: 0 for name in LABEL_NAMES}
    active_labels: List[str] = []
    ignored_labels: List[str] = []
    all_masked = True
    all_negative = True

    for keypoint_name in KEYPOINT_NAMES:
        label_name = keypoint_label_name(keypoint_name)
        status = status_by_name[keypoint_name]
        if status["label_mask"] == 1:
            label_mask[label_name] = 1
            label_targets[label_name] = int(status["blocked"])
            if status["blocked"]:
                active_labels.append(label_name)
                all_negative = False
        else:
            ignored_labels.append(label_name)
            all_masked = False
            all_negative = False

    if all_masked and all_negative:
        label_mask["no_occlusion"] = 1
        label_targets["no_occlusion"] = 1
        active_labels.append("no_occlusion")
    elif all_masked:
        label_mask["no_occlusion"] = 1
        label_targets["no_occlusion"] = 0
    else:
        ignored_labels.append("no_occlusion")

    return label_targets, label_mask, active_labels, ignored_labels


def load_font(font_size: int = 12) -> ImageFont.ImageFont:
    for font_name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_label_with_background(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    fill: Tuple[int, int, int],
    font: ImageFont.ImageFont,
) -> None:
    bbox = draw.textbbox(xy, text, font=font)
    background = (bbox[0] - 1, bbox[1] - 1, bbox[2] + 1, bbox[3] + 1)
    draw.rectangle(background, fill=TEXT_BG_COLOR)
    draw.text(xy, text, fill=fill, font=font)


def load_crop_image(crop_path: Optional[Path], original_image_path: Path, crop_box: Sequence[float]) -> Image.Image:
    if crop_path is not None and crop_path.exists():
        return Image.open(crop_path).convert("RGB")
    image = Image.open(original_image_path).convert("RGB")
    x1, y1, x2, y2 = [int(round(v)) for v in crop_box]
    return image.crop((x1, y1, x2, y2))


def visualize_record(record: dict, output_path: Path) -> None:
    crop_path = to_local_path(record.get("crop_path"))
    original_image_path = to_local_path(record.get("original_image_path"))
    if original_image_path is None:
        return

    crop_box = record["crop_box_xyxy_in_original"]
    image = load_crop_image(crop_path, original_image_path, crop_box)
    draw = ImageDraw.Draw(image)
    font = load_font(12)

    target_bbox = record["target_bbox_xyxy_in_original"]
    draw.rectangle(
        [
            target_bbox[0] - crop_box[0],
            target_bbox[1] - crop_box[1],
            target_bbox[2] - crop_box[0],
            target_bbox[3] - crop_box[1],
        ],
        outline=TARGET_BBOX_COLOR,
        width=2,
    )

    for candidate in record.get("candidate_occluders", []):
        bbox = candidate["bbox_xyxy"]
        rel = [
            bbox[0] - crop_box[0],
            bbox[1] - crop_box[1],
            bbox[2] - crop_box[0],
            bbox[3] - crop_box[1],
        ]
        draw.rectangle(rel, outline=OCCLUDER_COLOR, width=1)

    for keypoint_name in KEYPOINT_NAMES:
        status = record["keypoint_status"][keypoint_name]
        point = status["viz_point_xy"]
        if point is None:
            point = template_fallback_point(keypoint_name, crop_box)
        color = BLOCKED_COLOR if status["blocked"] else VISIBLE_COLOR
        x, y = float(point[0]), float(point[1])
        radius = 4
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(0, 0, 0))
        suffix = ""
        if status["truncated"]:
            suffix = " T"
        elif status["occluded_by_other"]:
            suffix = " O"
        draw_label_with_background(draw, (x + 5, y - 12), KEYPOINT_ABBREVIATIONS[keypoint_name] + suffix, fill=color, font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def parse_all_kitti_label_lines(path: Path) -> List[dict]:
    labels: List[dict] = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        parts = line.split()
        labels.append(
            {
                "line_index": index,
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


def build_kitti_normals_camera(rotation_y: float) -> np.ndarray:
    normals_local = []
    for keypoint_name in KEYPOINT_NAMES:
        right, up, front = NORMAL_TEMPLATE[keypoint_name]
        local_x = front
        local_y = -up
        local_z = -right
        normal = np.asarray([local_x, local_y, local_z], dtype=np.float64)
        normal /= np.linalg.norm(normal)
        normals_local.append(normal)
    normals_local_arr = np.asarray(normals_local, dtype=np.float64)
    return (kitti_mod.rot_y(rotation_y) @ normals_local_arr.T).T


def kitti_self_visible_mask(
    keypoints_camera: np.ndarray,
    rotation_y: float,
    threshold: float,
) -> List[int]:
    normals_camera = build_kitti_normals_camera(rotation_y)
    mask: List[int] = []
    for point_camera, normal_camera in zip(keypoints_camera, normals_camera):
        to_camera = -np.asarray(point_camera, dtype=np.float64)
        norm = np.linalg.norm(to_camera)
        if norm <= 1e-6:
            mask.append(0)
            continue
        direction = to_camera / norm
        mask.append(1 if float(np.dot(normal_camera, direction)) > threshold else 0)
    return mask


def build_kitti_records(args: argparse.Namespace) -> List[dict]:
    manifest_rows = {row["sample_annotation_token"]: row for row in load_jsonl(args.kitti_manifest)}
    projection_rows = load_jsonl(args.kitti_projections_jsonl)

    label_cache: Dict[Path, List[dict]] = {}
    records: List[dict] = []

    for projection in projection_rows:
        sample_annotation_token = projection["sample_annotation_token"]
        row = manifest_rows[sample_annotation_token]
        sample_token = projection["sample_token"]
        label_path = Path(kitti_mod.to_windows_path(row["kitti_label_path"]))
        calib_path = args.kitti_root / "training" / "calib" / f"{sample_token}.txt"
        if label_path not in label_cache:
            label_cache[label_path] = parse_all_kitti_label_lines(label_path)
        labels = label_cache[label_path]
        target_line_index = int(row["kitti_label_line_index"])
        target_label = labels[target_line_index]
        calib = kitti_mod.parse_kitti_calib(calib_path)
        P2 = calib["P2"].reshape(3, 4)

        keypoints_camera = np.asarray(
            [projection["keypoints_3d_camera_xyz"][name] for name in KEYPOINT_NAMES],
            dtype=np.float64,
        )
        keypoints_xy_raw, keypoint_depths_raw = kitti_mod.project_points(P2, keypoints_camera)

        image_w, image_h = row["image_size"]
        crop_box = [float(v) for v in row["bbox_xyxy"]]
        target_bbox = [float(v) for v in target_label["bbox_xyxy"]]

        candidate_occluders: List[dict] = []
        candidate_boxes: List[dict] = []
        for candidate in labels:
            if candidate["line_index"] == target_line_index:
                continue
            if candidate["class_name"] == "DontCare":
                continue
            overlap = bbox_intersection_over_target(target_bbox, candidate["bbox_xyxy"])
            if overlap <= 0.0:
                continue
            depth_near = kitti_box_near_depth(candidate)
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
        for keypoint_name, xy_raw, depth_raw in zip(
            KEYPOINT_NAMES,
            keypoints_xy_raw,
            keypoint_depths_raw,
        ):
            image_point = None
            crop_point = None
            viz_point = None
            blocked = 0
            occluded_by_other = 0
            truncated = 0
            label_mask = 1
            status = "negative"
            reason = "visible"
            occ_token = None
            occ_category = None

            if not math.isfinite(float(depth_raw)) or float(depth_raw) <= 1e-6:
                blocked = 1
                truncated = 1
                status = "positive"
                reason = "behind_camera"
            elif not np.isfinite(xy_raw[0]) or not np.isfinite(xy_raw[1]):
                blocked = 1
                truncated = 1
                status = "positive"
                reason = "projection_invalid"
            else:
                image_point = [float(xy_raw[0]), float(xy_raw[1])]
                crop_point = [float(xy_raw[0] - crop_box[0]), float(xy_raw[1] - crop_box[1])]
                inside_image = 0.0 <= image_point[0] <= image_w and 0.0 <= image_point[1] <= image_h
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
                        if candidate["depth_near"] + args.depth_margin >= float(depth_raw):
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
            else:
                viz_point = template_fallback_point(keypoint_name, crop_box)

            status_by_name[keypoint_name] = {
                "status": status,
                "reason": reason,
                "label_mask": int(label_mask),
                "blocked": int(blocked),
                "occluded_by_other": int(occluded_by_other),
                "truncated": int(truncated),
                "image_point_xy": round_list(image_point, 3),
                "crop_point_xy": round_list(crop_point, 3),
                "viz_point_xy": round_list(viz_point, 3),
                "depth_meters": None if not math.isfinite(float(depth_raw)) else round(float(depth_raw), 4),
                "occluder_annotation_token": occ_token,
                "occluder_category_name": occ_category,
            }

        label_targets, label_mask, active_labels, ignored_labels = build_label_fields(status_by_name)
        record_id = f"kitti::{sample_annotation_token}"
        split = assign_split("kitti", record_id, args.val_ratio)

        records.append(
            {
                "dataset": "kitti",
                "record_id": record_id,
                "crop_path": str(to_local_path(projection.get("crop_path"))),
                "original_image_path": str(to_local_path(projection.get("source_image_path"))),
                "sample_token": sample_token,
                "sample_data_token": sample_token,
                "sample_annotation_token": sample_annotation_token,
                "target_annotation_token": sample_annotation_token,
                "target_instance_token": sample_annotation_token,
                "camera_name": "CAM_FRONT",
                "category_name": "car",
                "crop_box_xyxy_in_original": round_list(crop_box, 2),
                "target_bbox_xyxy_in_original": round_list(target_bbox, 2),
                "keypoint_status": status_by_name,
                "candidate_occluders": candidate_occluders,
                "candidate_occluder_count": len(candidate_occluders),
                "label_targets": label_targets,
                "label_mask": label_mask,
                "active_labels": active_labels,
                "ignored_labels": ignored_labels,
                "split": split,
            }
        )

    return records


def build_nuscenes_records(args: argparse.Namespace) -> List[dict]:
    rows = load_jsonl(args.nuscenes_occlusion_jsonl)
    records: List[dict] = []

    for row in rows:
        status_by_name: Dict[str, dict] = {}
        for keypoint_name, debug in zip(KEYPOINT_NAMES, row["proxy_debug"]):
            status = debug["status"]
            reason = debug["reason"]
            image_point = debug.get("image_point_xy")
            crop_point = debug.get("crop_point_xy")
            blocked = 0
            occluded_by_other = 0
            truncated = 0
            label_mask = 1

            if status == "positive":
                blocked = 1
                occluded_by_other = 1
            elif status == "negative" or reason == "self_hidden":
                blocked = 0
                status = "negative"
                reason = "visible" if reason == "self_hidden" else reason
            elif reason in {"outside_image", "outside_crop", "behind_camera", "projection_invalid"}:
                blocked = 1
                truncated = 1
                status = "positive"

            viz_point = crop_point
            if crop_point is not None and truncated:
                viz_point = clip_point_to_crop(crop_point, row["crop_box_xyxy_in_original"])
            elif viz_point is None:
                viz_point = template_fallback_point(keypoint_name, row["crop_box_xyxy_in_original"])

            status_by_name[keypoint_name] = {
                "status": status,
                "reason": reason,
                "label_mask": int(label_mask),
                "blocked": int(blocked),
                "occluded_by_other": int(occluded_by_other),
                "truncated": int(truncated),
                "image_point_xy": round_list(image_point, 3),
                "crop_point_xy": round_list(crop_point, 3),
                "viz_point_xy": round_list(viz_point, 3),
                "depth_meters": debug.get("depth_meters"),
                "occluder_annotation_token": debug.get("occluder_annotation_token"),
                "occluder_category_name": debug.get("occluder_category_name"),
            }

        label_targets, label_mask, active_labels, ignored_labels = build_label_fields(status_by_name)
        record_id = f"nuscenes::{row['record_id']}"
        split = assign_split("nuscenes", record_id, args.val_ratio)

        records.append(
            {
                "dataset": "nuscenes",
                "record_id": record_id,
                "crop_path": str(to_local_path(row.get("crop_path"))),
                "original_image_path": str(to_local_path(row.get("original_image_path"))),
                "sample_token": row["sample_token"],
                "sample_data_token": row["sample_data_token"],
                "sample_annotation_token": row["sample_annotation_token"],
                "target_annotation_token": row["sample_annotation_token"],
                "target_instance_token": row["target_instance_token"],
                "camera_name": row["camera_name"],
                "category_name": row["category_name"],
                "crop_box_xyxy_in_original": row["crop_box_xyxy_in_original"],
                "target_bbox_xyxy_in_original": row["target_bbox_xyxy_in_original"],
                "keypoint_status": status_by_name,
                "candidate_occluders": row.get("candidate_occluders", []),
                "candidate_occluder_count": int(row.get("candidate_occluder_count", 0)),
                "label_targets": label_targets,
                "label_mask": label_mask,
                "active_labels": active_labels,
                "ignored_labels": ignored_labels,
                "split": split,
            }
        )

    return records


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def maybe_render_visualizations(records: Sequence[dict], output_dir: Path, min_w: int, min_h: int) -> int:
    count = 0
    for index, record in enumerate(records, start=1):
        crop_w, crop_h = crop_size_from_box(record["crop_box_xyxy_in_original"])
        if crop_w < min_w or crop_h < min_h:
            continue
        file_name = f"{index:04d}__{record['dataset']}__{record['sample_annotation_token']}.jpg"
        visualize_record(record, output_dir / file_name)
        count += 1
    return count


def occluded_fraction(record: dict) -> float:
    occluded_count = sum(int(record["keypoint_status"][name]["occluded_by_other"]) for name in KEYPOINT_NAMES)
    return float(occluded_count) / float(len(KEYPOINT_NAMES))


def filter_heavily_occluded_records(records: Sequence[dict], max_fraction: float) -> Tuple[List[dict], dict]:
    if max_fraction > 1.0:
        return list(records), {"removed_count": 0, "kept_count": len(records), "removed_by_dataset": {}, "threshold": max_fraction}

    kept: List[dict] = []
    removed_by_dataset = Counter()
    for record in records:
        if occluded_fraction(record) >= max_fraction:
            removed_by_dataset[record["dataset"]] += 1
            continue
        kept.append(record)

    return kept, {
        "removed_count": int(len(records) - len(kept)),
        "kept_count": int(len(kept)),
        "removed_by_dataset": dict(removed_by_dataset),
        "threshold": float(max_fraction),
    }


def summarize_records(records: Sequence[dict]) -> dict:
    positive_counts = Counter()
    masked_counts = Counter()
    occluded_counts = Counter()
    truncated_counts = Counter()
    dataset_counts = Counter()
    split_counts = Counter()

    for record in records:
        dataset_counts[record["dataset"]] += 1
        split_counts[f"{record['dataset']}:{record['split']}"] += 1
        for keypoint_name in KEYPOINT_NAMES:
            label_name = keypoint_label_name(keypoint_name)
            status = record["keypoint_status"][keypoint_name]
            if status["label_mask"]:
                masked_counts[label_name] += 1
            if status["blocked"]:
                positive_counts[label_name] += 1
            if status["occluded_by_other"]:
                occluded_counts[label_name] += 1
            if status["truncated"]:
                truncated_counts[label_name] += 1

    return {
        "record_count": len(records),
        "dataset_counts": dict(dataset_counts),
        "split_counts": dict(split_counts),
        "positive_counts": dict(positive_counts),
        "masked_counts": dict(masked_counts),
        "occluded_counts": dict(occluded_counts),
        "truncated_counts": dict(truncated_counts),
        "mean_active_labels_per_record": round(
            float(np.mean([len(record["active_labels"]) for record in records])) if records else 0.0,
            4,
        ),
    }


def main() -> None:
    args = parse_args()
    args.output_kitti_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_nuscenes_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_combined_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.kitti_viz_dir.mkdir(parents=True, exist_ok=True)
    args.nuscenes_viz_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Building KITTI labels")
    kitti_records = build_kitti_records(args)
    print(f"  built {len(kitti_records)} KITTI records")

    print("[2/5] Building nuScenes labels")
    nuscenes_records = build_nuscenes_records(args)
    print(f"  built {len(nuscenes_records)} nuScenes records")

    kitti_records, kitti_filter_info = filter_heavily_occluded_records(kitti_records, args.max_occluded_fraction)
    nuscenes_records, nuscenes_filter_info = filter_heavily_occluded_records(nuscenes_records, args.max_occluded_fraction)

    print("[3/5] Writing JSONL outputs")
    combined_records = list(kitti_records) + list(nuscenes_records)
    write_jsonl(args.output_kitti_jsonl, kitti_records)
    write_jsonl(args.output_nuscenes_jsonl, nuscenes_records)
    write_jsonl(args.output_combined_jsonl, combined_records)

    print("[4/5] Rendering 150x150+ visualizations")
    kitti_viz_count = maybe_render_visualizations(kitti_records, args.kitti_viz_dir, args.min_viz_width, args.min_viz_height)
    nuscenes_viz_count = maybe_render_visualizations(nuscenes_records, args.nuscenes_viz_dir, args.min_viz_width, args.min_viz_height)

    print("[5/5] Writing summary")
    summary = {
        "annotation_version": "clip_keypoint_visibility_v2_all12",
        "label_semantics": "Every keypoint receives a label. Positive means occluded by another labeled object or clipped out of the crop/image.",
        "min_viz_width": args.min_viz_width,
        "min_viz_height": args.min_viz_height,
        "depth_margin_m": args.depth_margin,
        "self_visibility_threshold_kitti": args.self_visibility_threshold,
        "self_hidden_policy": "not used; all keypoints remain labeled",
        "max_occluded_fraction": args.max_occluded_fraction,
        "inputs": {
            "kitti_projections_jsonl": str(args.kitti_projections_jsonl),
            "kitti_manifest": str(args.kitti_manifest),
            "nuscenes_occlusion_jsonl": str(args.nuscenes_occlusion_jsonl),
        },
        "outputs": {
            "kitti_jsonl": str(args.output_kitti_jsonl),
            "nuscenes_jsonl": str(args.output_nuscenes_jsonl),
            "combined_jsonl": str(args.output_combined_jsonl),
            "kitti_viz_dir": str(args.kitti_viz_dir),
            "nuscenes_viz_dir": str(args.nuscenes_viz_dir),
        },
        "filters": {
            "kitti": kitti_filter_info,
            "nuscenes": nuscenes_filter_info,
        },
        "kitti": summarize_records(kitti_records),
        "nuscenes": summarize_records(nuscenes_records),
        "combined": summarize_records(combined_records),
        "visualization_counts": {
            "kitti": kitti_viz_count,
            "nuscenes": nuscenes_viz_count,
        },
    }
    args.output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote KITTI labels to {args.output_kitti_jsonl}")
    print(f"Wrote nuScenes labels to {args.output_nuscenes_jsonl}")
    print(f"Wrote combined labels to {args.output_combined_jsonl}")
    print(f"Wrote summary to {args.output_summary}")
    print(f"Rendered {kitti_viz_count} KITTI visualizations to {args.kitti_viz_dir}")
    print(f"Rendered {nuscenes_viz_count} nuScenes visualizations to {args.nuscenes_viz_dir}")


if __name__ == "__main__":
    main()
