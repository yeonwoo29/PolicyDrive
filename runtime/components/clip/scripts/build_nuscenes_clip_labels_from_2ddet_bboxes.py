#!/usr/bin/env python3
"""Build CLIP occlusion labels from accepted 2ddet nuScenes detections.

Accepted samples are detector boxes greedily matched to manifest GT boxes with
IoU >= threshold. Crops are saved first, so CLIP training reads crop files
directly instead of cropping source nuScenes images on every epoch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, OrderedDict
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_clip_keypoint_visibility_labels as clip_mod  # noqa: E402
import generate_kitti_template_keypoints as kitti_mod  # noqa: E402
import generate_nuscenes_full_clip_labels as full_mod  # noqa: E402
import generate_nuscenes_keypoint_occlusion as nusc_mod  # noqa: E402


KEYPOINT_NAMES = list(nusc_mod.KEYPOINT_NAMES)
KEYPOINT_ABBREVIATIONS = dict(kitti_mod.KEYPOINT_ABBREVIATIONS)
VISIBLE = (35, 210, 80)
BLOCKED = (245, 65, 65)
TARGET = (70, 160, 255)
DETECTION = (255, 255, 0)
OCCLUDER = (255, 170, 0)
TEXT_BG = (0, 0, 0)
TEXT = (255, 255, 255)


class LRUCache:
    def __init__(self, max_size: int) -> None:
        self.max_size = max(1, int(max_size))
        self.store: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str) -> Optional[object]:
        if key not in self.store:
            return None
        value = self.store.pop(key)
        self.store[key] = value
        return value

    def put(self, key: str, value: object) -> None:
        if key in self.store:
            self.store.pop(key)
        self.store[key] = value
        if len(self.store) > self.max_size:
            self.store.popitem(last=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(r"D:\data\nuscene\exports\vehicle_crops_trainval_6view_manifest.jsonl"))
    parser.add_argument("--nuscenes-root", type=Path, default=Path(r"D:\data\nuscene"))
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--category", default="car")
    parser.add_argument("--iou-threshold", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--depth-margin", type=float, default=0.5)
    parser.add_argument("--max-occluder-area-ratio", type=float, default=0.85)
    parser.add_argument("--min-occluder-target-overlap", type=float, default=1e-6)
    parser.add_argument("--annotation-cache-db", type=Path, default=Path(r"C:\workspace\clip\outputs\cache\nuscenes_sample_annotation.sqlite3"))
    parser.add_argument("--crop-dir", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--viz-dir", type=Path, required=True)
    parser.add_argument("--viz-count", type=int, default=100)
    parser.add_argument("--image-quality", type=int, default=92)
    parser.add_argument("--sample-cache-size", type=int, default=2048)
    parser.add_argument("--projected-cache-size", type=int, default=4096)
    parser.add_argument("--progress-every", type=int, default=5000)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output JSONL and skip already-written record_id values.",
    )
    return parser.parse_args()


def _sign(value: float) -> float:
    if value > 0:
        return 1.0
    if value < 0:
        return -1.0
    return 0.0


def install_kitti_template_for_nuscenes() -> None:
    specs = []
    for name in nusc_mod.KEYPOINT_NAMES:
        kitti_x_right, kitti_y_up, kitti_z_front = kitti_mod.KP_TEMPLATE[name]
        nusc_x_front = kitti_z_front
        nusc_y_left = -kitti_x_right
        nusc_z_up = kitti_y_up
        specs.append(
            {
                "name": name,
                "kind": name.split("-", 1)[0].lower(),
                "xyz": (nusc_x_front, nusc_y_left, nusc_z_up),
                "normal": (_sign(nusc_x_front), _sign(nusc_y_left), _sign(nusc_z_up)),
            }
        )
    nusc_mod.KEYPOINT_SPECS = specs
    nusc_mod.self_visible_mask = lambda keypoints_global, normals_local, ann_row, camera_center, threshold: [True] * len(keypoints_global)


def to_windows_path(path_value: str | None) -> str | None:
    if not path_value:
        return None
    if path_value.startswith("/mnt/"):
        parts = PurePosixPath(path_value).parts
        if len(parts) > 3:
            return str(Path(parts[2].upper() + ":\\", *parts[3:]))
    return path_value


def to_local_path(path_value: str | None) -> Path | None:
    if not path_value:
        return None
    if sys.platform.startswith("linux") and len(path_value) >= 3 and path_value[1] == ":":
        return Path(f"/mnt/{path_value[0].lower()}/{path_value[3:].replace(chr(92), '/')}")
    return Path(to_windows_path(path_value) or path_value)


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max((ax2 - ax1) * (ay2 - ay1), 1e-6)
    area_b = max((bx2 - bx1) * (by2 - by1), 1e-6)
    return float(inter / max(area_a + area_b - inter, 1e-6))


def clamp_box(box: Sequence[float], image_size: Tuple[int, int]) -> List[float]:
    width, height = image_size
    x1 = max(0.0, min(float(box[0]), float(width - 1)))
    y1 = max(0.0, min(float(box[1]), float(height - 1)))
    x2 = max(x1 + 1.0, min(float(box[2]), float(width)))
    y2 = max(y1 + 1.0, min(float(box[3]), float(height)))
    return [x1, y1, x2, y2]


def assign_split(record_id: str, val_ratio: float) -> str:
    digest = hashlib.md5(f"2ddet-nuscenes:{record_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big", signed=False) / float(2**32)
    return "val" if bucket < val_ratio else "train"


def collect_manifest_tokens(predictions_jsonl: Path) -> set[str]:
    tokens: set[str] = set()
    with predictions_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            tokens.update(token for token in row.get("manifest_annotation_tokens", []) if token)
    return tokens


def load_manifest_targets(manifest: Path, wanted_tokens: set[str], category: str) -> Dict[str, dict]:
    targets: Dict[str, dict] = {}
    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            token = row.get("sample_annotation_token")
            if token not in wanted_tokens or row.get("category_name") != category:
                continue
            bbox = full_mod.parse_target_bbox(row)
            if bbox is None:
                continue
            targets[token] = {
                "sample_token": row["sample_token"],
                "sample_data_token": row["sample_data_token"],
                "sample_annotation_token": token,
                "instance_token": row.get("instance_token"),
                "camera_name": row.get("camera_name"),
                "category_name": row.get("category_name"),
                "visibility_token": row.get("visibility_token"),
                "target_bbox_xyxy": bbox,
                "source_image_path": row.get("source_image_path"),
            }
    return targets


def load_existing_output(output_jsonl: Path) -> tuple[set[str], Counter, Counter, int]:
    record_ids: set[str] = set()
    split_counts: Counter = Counter()
    positive_counts: Counter = Counter()
    broken_lines = 0
    if not output_jsonl.exists():
        return record_ids, split_counts, positive_counts, broken_lines

    with output_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                broken_lines += 1
                continue
            record_id = record.get("record_id")
            if record_id:
                record_ids.add(str(record_id))
            split = record.get("split")
            if split:
                split_counts[str(split)] += 1
            for label in record.get("active_labels") or []:
                positive_counts[str(label)] += 1
    return record_ids, split_counts, positive_counts, broken_lines


def greedy_match_detections(prediction_row: dict, gt_rows: List[dict], iou_threshold: float) -> List[Tuple[dict, dict, float]]:
    detections = sorted(prediction_row.get("detections", []), key=lambda item: float(item.get("score", 0.0)), reverse=True)
    unmatched = {row["sample_annotation_token"]: row for row in gt_rows}
    matches: List[Tuple[dict, dict, float]] = []
    for detection in detections:
        det_box = detection.get("bbox_xyxy")
        if not det_box:
            continue
        best_token = None
        best_iou = 0.0
        for token, gt in unmatched.items():
            value = iou_xyxy(det_box, gt["target_bbox_xyxy"])
            if value > best_iou:
                best_iou = value
                best_token = token
        if best_token is None or best_iou < iou_threshold:
            continue
        matches.append((detection, unmatched.pop(best_token), best_iou))
        if not unmatched:
            break
    return matches


def save_detection_crop(source_image_path: str, detection_box: Sequence[float], image_size: Tuple[int, int], output_path: Path, quality: int) -> List[float]:
    image_path = to_local_path(source_image_path)
    if image_path is None or not image_path.exists():
        raise FileNotFoundError(source_image_path)
    crop_box = clamp_box(detection_box, image_size)
    image = Image.open(image_path).convert("RGB")
    crop = image.crop((int(math.floor(crop_box[0])), int(math.floor(crop_box[1])), int(math.ceil(crop_box[2])), int(math.ceil(crop_box[3]))))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(output_path, quality=quality)
    return crop_box


def build_statuses(
    target_ann: dict,
    crop_box: Sequence[float],
    target_bbox: Sequence[float],
    annotations: List[dict],
    ego_row: dict,
    calib_row: dict,
    image_size: Tuple[int, int],
    instance_category_names: Dict[str, str],
    args: argparse.Namespace,
) -> tuple[dict, list[dict]]:
    intrinsic = np.asarray(calib_row["camera_intrinsic"], dtype=np.float64)
    projected_entries = full_mod.build_projected_boxes(annotations, ego_row, calib_row, image_size, instance_category_names)
    candidate_entries = []
    for candidate in projected_entries:
        if candidate["annotation_token"] == target_ann["token"]:
            continue
        if not candidate.get("official_eval_valid", False):
            continue
        if not full_mod.valid_occluder_candidate(
            candidate,
            target_bbox=target_bbox,
            image_size=image_size,
            max_area_ratio=args.max_occluder_area_ratio,
            min_target_overlap=args.min_occluder_target_overlap,
        ):
            continue
        candidate_entries.append(candidate)

    local_keypoints, _normals = nusc_mod.build_local_keypoints(target_ann["size"])
    global_keypoints = nusc_mod.box_local_to_global(local_keypoints, target_ann)
    keypoints_camera = nusc_mod.global_to_camera(global_keypoints, ego_row, calib_row)
    keypoints_xy, keypoint_depths = nusc_mod.project_camera_points(keypoints_camera, intrinsic)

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
        occluder_token = None
        occluder_category = None

        if not math.isfinite(float(depth)) or abs(float(depth)) <= 1e-4 or not np.isfinite(point_xy[0]) or not np.isfinite(point_xy[1]):
            blocked = 1
            truncated = 1
            status = "positive"
            reason = "projection_invalid"
        else:
            image_point = [float(point_xy[0]), float(point_xy[1])]
            crop_point = [float(point_xy[0] - crop_box[0]), float(point_xy[1] - crop_box[1])]
            inside_image = 0.0 <= image_point[0] <= image_size[0] and 0.0 <= image_point[1] <= image_size[1]
            inside_crop = 0.0 <= crop_point[0] <= (crop_box[2] - crop_box[0]) and 0.0 <= crop_point[1] <= (crop_box[3] - crop_box[1])
            if not inside_image:
                blocked = 1
                truncated = 1
                status = "positive"
                reason = "outside_image"
            elif not inside_crop:
                blocked = 1
                truncated = 1
                status = "positive"
                reason = "outside_detection_crop"
            else:
                best_candidate = None
                best_depth = float("inf")
                for candidate in candidate_entries:
                    if not clip_mod.point_in_box(image_point, candidate["bbox_xyxy"]):
                        continue
                    if candidate["depth_near"] + args.depth_margin >= float(depth):
                        continue
                    if candidate["depth_near"] < best_depth:
                        best_candidate = candidate
                        best_depth = float(candidate["depth_near"])
                if best_candidate is not None:
                    blocked = 1
                    occluded_by_other = 1
                    status = "positive"
                    reason = "covered_by_closer_object"
                    occluder_token = best_candidate["annotation_token"]
                    occluder_category = best_candidate["category_name"]

        if crop_point is not None:
            viz_point = crop_point if not truncated else clip_mod.clip_point_to_crop(crop_point, crop_box)
        if viz_point is None:
            viz_point = clip_mod.template_fallback_point(keypoint_name, crop_box)

        status_by_name[keypoint_name] = {
            "status": status,
            "reason": reason,
            "label_mask": 1,
            "blocked": int(blocked),
            "occluded_by_other": int(occluded_by_other),
            "truncated": int(truncated),
            "image_point_xy": clip_mod.round_list(image_point, 3),
            "crop_point_xy": clip_mod.round_list(crop_point, 3),
            "viz_point_xy": clip_mod.round_list(viz_point, 3),
            "depth_meters": None if not math.isfinite(float(depth)) else round(float(depth), 4),
            "occluder_annotation_token": occluder_token,
            "occluder_category_name": occluder_category,
        }

    candidate_occluders = []
    for candidate in candidate_entries:
        overlap = clip_mod.bbox_intersection_over_target(target_bbox, candidate["bbox_xyxy"])
        candidate_occluders.append(
            {
                "annotation_token": candidate["annotation_token"],
                "category_name": candidate["category_name"],
                "bbox_xyxy": clip_mod.round_list(candidate["bbox_xyxy"], 2),
                "depth_center": round(float(candidate["depth_center"]), 4),
                "depth_near": round(float(candidate["depth_near"]), 4),
                "center_distance": round(float(candidate.get("center_distance", 0.0)), 4),
                "num_lidar_pts": int(candidate.get("num_lidar_pts", 0)),
                "num_radar_pts": int(candidate.get("num_radar_pts", 0)),
                "intersection_over_target_area": round(float(overlap), 4),
            }
        )
    return status_by_name, candidate_occluders


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font, fill=TEXT) -> None:
    bbox = draw.textbbox(xy, text, font=font)
    draw.rectangle((bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2), fill=TEXT_BG)
    draw.text(xy, text, fill=fill, font=font)


def rel_box(box: Sequence[float], crop_box: Sequence[float], scale: float) -> List[float]:
    return [
        (float(box[0]) - float(crop_box[0])) * scale,
        (float(box[1]) - float(crop_box[1])) * scale,
        (float(box[2]) - float(crop_box[0])) * scale,
        (float(box[3]) - float(crop_box[1])) * scale,
    ]


def render_visualization(record: dict, output_path: Path) -> None:
    crop_path = to_local_path(record.get("crop_path"))
    if crop_path is None or not crop_path.exists():
        return
    image = Image.open(crop_path).convert("RGB")
    scale = max(1.0, 360.0 / max(image.width, 1))
    if scale != 1.0:
        image = image.resize((int(image.width * scale), int(image.height * scale)))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    crop_box = record["crop_box_xyxy_in_original"]
    draw.rectangle(rel_box(record["target_bbox_xyxy_in_original"], crop_box, scale), outline=TARGET, width=2)
    draw.rectangle(rel_box(record["detector_bbox_xyxy_in_original"], crop_box, scale), outline=DETECTION, width=2)
    for candidate in record.get("candidate_occluders", []):
        draw.rectangle(rel_box(candidate["bbox_xyxy"], crop_box, scale), outline=OCCLUDER, width=2)
    for name in KEYPOINT_NAMES:
        status = record["keypoint_status"][name]
        point = status.get("viz_point_xy")
        if not point:
            continue
        x, y = float(point[0]) * scale, float(point[1]) * scale
        color = BLOCKED if int(status.get("blocked", 0)) else VISIBLE
        radius = 5
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(0, 0, 0), width=2)
        draw_text(draw, (int(x + 7), int(y - 9)), KEYPOINT_ABBREVIATIONS[name], font, fill=color)
    panel_h = 145
    canvas = Image.new("RGB", (image.width, image.height + panel_h), (245, 245, 245))
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    y = image.height + 8
    draw_text(draw, (8, y), "2ddet bbox crop + IoU>=0.80 + KITTI KP_TEMPLATE nuScenes label", font)
    y += 20
    draw_text(draw, (8, y), f"split={record.get('split')} camera={record.get('camera_name')} IoU={record.get('match_iou')} score={record.get('detector_score')}", font)
    y += 20
    draw_text(draw, (8, y), "green=visible red=occluded/truncated blue=GT yellow=detector orange=occluder", font)
    y += 20
    draw_text(draw, (8, y), "active_labels: " + (", ".join(record.get("active_labels", [])) or "(none)"), font, fill=(20, 100, 20))
    y += 20
    draw_text(draw, (8, y), f"record_id={record.get('record_id')}", font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def main() -> None:
    args = parse_args()
    install_kitti_template_for_nuscenes()
    meta_root = args.nuscenes_root / args.version

    print("[1/7] Collecting GT tokens from prediction JSONL", flush=True)
    wanted_tokens = collect_manifest_tokens(args.predictions_jsonl)
    print(f"  wanted_gt_tokens={len(wanted_tokens)}", flush=True)

    print("[2/7] Loading manifest GT boxes", flush=True)
    manifest_targets = load_manifest_targets(args.manifest, wanted_tokens, args.category)
    by_sample_data: Dict[str, List[dict]] = {}
    for row in manifest_targets.values():
        by_sample_data.setdefault(row["sample_data_token"], []).append(row)
    print(f"  manifest_targets={len(manifest_targets)} sample_data={len(by_sample_data)}", flush=True)

    print("[3/7] Loading nuScenes metadata/cache", flush=True)
    sample_data_rows = full_mod.extract_sample_data_rows(meta_root, set(by_sample_data))
    ego_pose_rows = full_mod.extract_ego_pose_rows(meta_root, {row["ego_pose_token"] for row in sample_data_rows.values()})
    calibrated_sensors = {row["token"]: row for row in nusc_mod.load_json(meta_root / "calibrated_sensor.json")}
    instance_category_names = nusc_mod.load_instance_category_names(meta_root)
    full_mod.ensure_annotation_cache(meta_root, args.annotation_cache_db, rebuild=False)
    annotation_store = full_mod.AnnotationStore(args.annotation_cache_db)
    sample_cache = LRUCache(args.sample_cache_size)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.crop_dir.mkdir(parents=True, exist_ok=True)
    args.viz_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    existing_record_ids: set[str] = set()
    split_counts = Counter()
    positive_counts = Counter()
    if args.resume:
        existing_record_ids, split_counts, positive_counts, broken_lines = load_existing_output(args.output_jsonl)
        stats["resume_existing_records"] = len(existing_record_ids)
        stats["resume_existing_broken_lines"] = broken_lines
        print(f"  resume_existing_records={len(existing_record_ids)} broken_lines={broken_lines}", flush=True)

    images_dir = args.viz_dir / "images"
    visualized = len(list(images_dir.glob("*.jpg"))) if args.resume and images_dir.exists() else 0

    print("[4/7] Matching detections, saving crops, writing labels", flush=True)
    open_mode = "a" if args.resume and args.output_jsonl.exists() else "w"
    try:
        with args.output_jsonl.open(open_mode, encoding="utf-8") as out:
            with args.predictions_jsonl.open("r", encoding="utf-8") as handle:
                for line_index, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    prediction_row = json.loads(line)
                    sample_data_token = prediction_row["sample_data_token"]
                    gt_rows = by_sample_data.get(sample_data_token, [])
                    if not gt_rows:
                        stats["no_gt_for_sample_data"] += 1
                        continue
                    image_size_raw = prediction_row.get("image_size") or {}
                    image_size = (int(image_size_raw.get("width", 1600)), int(image_size_raw.get("height", 900)))
                    sample_data_row = sample_data_rows.get(sample_data_token)
                    if sample_data_row is None:
                        stats["missing_sample_data"] += 1
                        continue
                    ego_row = ego_pose_rows.get(sample_data_row["ego_pose_token"])
                    calib_row = calibrated_sensors.get(sample_data_row["calibrated_sensor_token"])
                    if ego_row is None or calib_row is None:
                        stats["missing_pose_or_calib"] += 1
                        continue

                    matches = greedy_match_detections(prediction_row, gt_rows, args.iou_threshold)
                    stats["images_seen"] += 1
                    stats["detections_seen"] += len(prediction_row.get("detections", []))
                    stats["accepted_matches"] += len(matches)
                    if not matches:
                        continue

                    annotations = sample_cache.get(prediction_row["sample_token"])
                    if annotations is None:
                        annotations = annotation_store.load_sample_annotations(prediction_row["sample_token"])
                        sample_cache.put(prediction_row["sample_token"], annotations)
                    annotations = list(annotations)
                    annotation_by_token = {ann["token"]: ann for ann in annotations}

                    for detection, gt_row, match_iou in matches:
                        detection_suffix = str(detection.get("detection_id", "")).split("#")[-1]
                        record_id = f"nuscenes-2ddet::{sample_data_token}__{gt_row['sample_annotation_token']}__{detection_suffix}"
                        if record_id in existing_record_ids:
                            stats["resume_skipped_records"] += 1
                            continue

                        target_ann = annotation_by_token.get(gt_row["sample_annotation_token"])
                        if target_ann is None:
                            stats["missing_target_annotation"] += 1
                            continue
                        target_category_name = instance_category_names.get(target_ann["instance_token"], gt_row.get("category_name"))
                        if not full_mod.valid_for_official_detection_eval(target_ann, target_category_name, ego_row):
                            stats["official_eval_target_filter"] += 1
                            continue

                        split_seed = f"{sample_data_token}__{gt_row['sample_annotation_token']}__{detection['detection_id']}"
                        split = assign_split(split_seed, args.val_ratio)
                        crop_file = args.crop_dir / split / prediction_row["camera_name"] / f"{sample_data_token}__{gt_row['sample_annotation_token']}__{detection_suffix}.jpg"
                        crop_box = save_detection_crop(
                            prediction_row["source_image_path"],
                            detection["bbox_xyxy"],
                            image_size,
                            crop_file,
                            args.image_quality,
                        )
                        status_by_name, candidate_occluders = build_statuses(
                            target_ann=target_ann,
                            crop_box=crop_box,
                            target_bbox=gt_row["target_bbox_xyxy"],
                            annotations=annotations,
                            ego_row=ego_row,
                            calib_row=calib_row,
                            image_size=image_size,
                            instance_category_names=instance_category_names,
                            args=args,
                        )
                        label_targets, label_mask, active_labels, ignored_labels = clip_mod.build_label_fields(status_by_name)
                        record = {
                            "dataset": "nuscenes_2ddet_bbox",
                            "record_id": record_id,
                            "crop_path": str(crop_file),
                            "original_image_path": to_windows_path(prediction_row.get("source_image_path")),
                            "sample_token": prediction_row["sample_token"],
                            "sample_data_token": sample_data_token,
                            "sample_annotation_token": gt_row["sample_annotation_token"],
                            "target_annotation_token": gt_row["sample_annotation_token"],
                            "target_instance_token": gt_row.get("instance_token") or target_ann["instance_token"],
                            "camera_name": prediction_row["camera_name"],
                            "category_name": gt_row.get("category_name"),
                            "visibility_token": gt_row.get("visibility_token"),
                            "target_eval_class": full_mod.eval_class_from_category(target_category_name),
                            "target_center_distance": round(full_mod.center_distance_xy(target_ann, ego_row), 4),
                            "target_num_lidar_pts": int(target_ann.get("num_lidar_pts", 0)),
                            "target_num_radar_pts": int(target_ann.get("num_radar_pts", 0)),
                            "crop_box_xyxy_in_original": clip_mod.round_list(crop_box, 2),
                            "detector_bbox_xyxy_in_original": clip_mod.round_list(detection["bbox_xyxy"], 3),
                            "detector_score": float(detection.get("score", 0.0)),
                            "detection_id": detection.get("detection_id"),
                            "match_iou": round(float(match_iou), 4),
                            "target_bbox_xyxy_in_original": clip_mod.round_list(gt_row["target_bbox_xyxy"], 2),
                            "keypoint_status": status_by_name,
                            "candidate_occluders": candidate_occluders,
                            "candidate_occluder_count": len(candidate_occluders),
                            "label_targets": label_targets,
                            "label_mask": label_mask,
                            "active_labels": active_labels,
                            "ignored_labels": ignored_labels,
                            "split": split,
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        existing_record_ids.add(record_id)
                        split_counts[split] += 1
                        for label in active_labels:
                            positive_counts[label] += 1
                        if visualized < args.viz_count:
                            render_visualization(record, args.viz_dir / "images" / f"{visualized + 1:03d}__{prediction_row['camera_name']}__{gt_row['sample_annotation_token']}.jpg")
                            visualized += 1

                    if line_index % args.progress_every == 0:
                        print(f"  lines={line_index} accepted={stats['accepted_matches']} written={sum(split_counts.values())}", flush=True)
                    if args.max_records > 0 and sum(split_counts.values()) >= args.max_records:
                        break
    finally:
        annotation_store.close()

    print("[5/7] Writing summary", flush=True)
    summary = {
        "predictions_jsonl": str(args.predictions_jsonl),
        "manifest": str(args.manifest),
        "output_jsonl": str(args.output_jsonl),
        "crop_dir": str(args.crop_dir),
        "viz_dir": str(args.viz_dir),
        "iou_threshold": args.iou_threshold,
        "stats": dict(stats),
        "split_counts": dict(split_counts),
        "positive_counts": dict(positive_counts),
        "visualized": visualized,
        "label_rule": "Accepted 2ddet detections only: greedy GT match IoU >= threshold, official eval target filter, KITTI KP_TEMPLATE projected into nuScenes 3D box, invalid occluder filters enabled.",
    }
    args.output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.viz_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
