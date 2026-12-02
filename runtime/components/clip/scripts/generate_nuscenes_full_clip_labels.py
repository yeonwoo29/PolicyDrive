#!/usr/bin/env python3
"""Generate full-dataset CLIP-ready keypoint labels for nuScenes car crops.

This sweep uses every `car` crop in the 6-view trainval manifest.
Each keypoint is labeled positive when it is:
- occluded by a closer projected object, or
- clipped out of the image/crop ("truncated" for crop-view use).

Visualizations are rendered only for sufficiently large target boxes and use:
- red points: occluded or truncated,
- blue points: not occluded.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import ImageDraw

import generate_clip_keypoint_visibility_labels as clip_mod
import generate_nuscenes_keypoint_occlusion as nusc_mod


KEYPOINT_NAMES = list(clip_mod.KEYPOINT_NAMES)
VISIBLE_COLOR = clip_mod.VISIBLE_COLOR
BLOCKED_COLOR = clip_mod.BLOCKED_COLOR
TARGET_BBOX_COLOR = clip_mod.TARGET_BBOX_COLOR
OCCLUDER_COLOR = clip_mod.OCCLUDER_COLOR


class LRUCache:
    def __init__(self, max_size: int) -> None:
        self.max_size = max(1, int(max_size))
        self._store: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str) -> Optional[object]:
        if key not in self._store:
            return None
        value = self._store.pop(key)
        self._store[key] = value
        return value

    def put(self, key: str, value: object) -> None:
        if key in self._store:
            self._store.pop(key)
        self._store[key] = value
        if len(self._store) > self.max_size:
            self._store.popitem(last=False)


class AnnotationStore:
    def __init__(self, db_path: Path) -> None:
        self.conn = sqlite3.connect(str(db_path))

    def close(self) -> None:
        self.conn.close()

    def load_sample_annotations(self, sample_token: str) -> List[dict]:
        rows = self.conn.execute(
            """
            SELECT
                token,
                sample_token,
                instance_token,
                translation_json,
                size_json,
                rotation_json,
                num_lidar_pts,
                num_radar_pts
            FROM sample_annotations
            WHERE sample_token = ?
            """,
            (sample_token,),
        ).fetchall()
        annotations: List[dict] = []
        for (
            token,
            sample_token_value,
            instance_token,
            translation_json,
            size_json,
            rotation_json,
            num_lidar_pts,
            num_radar_pts,
        ) in rows:
            annotations.append(
                {
                    "token": token,
                    "sample_token": sample_token_value,
                    "instance_token": instance_token,
                    "translation": json.loads(translation_json),
                    "size": json.loads(size_json),
                    "rotation": json.loads(rotation_json),
                    "num_lidar_pts": int(num_lidar_pts),
                    "num_radar_pts": int(num_radar_pts),
                }
            )
        return annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"D:\data\nuscene\exports\vehicle_crops_trainval_6view_manifest.jsonl"),
        help="Path to the crop manifest JSONL.",
    )
    parser.add_argument(
        "--nuscenes-root",
        type=Path,
        default=Path(r"D:\data\nuscene"),
        help="nuScenes root directory containing samples/ and v1.0-trainval/.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1.0-trainval",
        help="nuScenes metadata version directory name.",
    )
    parser.add_argument(
        "--category",
        type=str,
        default="car",
        help="Target category_name in the crop manifest.",
    )
    parser.add_argument(
        "--depth-margin",
        type=float,
        default=0.5,
        help="Required depth gap in meters for an occluder to be considered closer.",
    )
    parser.add_argument(
        "--self-visibility-threshold",
        type=float,
        default=0.05,
        help="Dot-product threshold for self-hidden keypoints.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Deterministic validation split ratio.",
    )
    parser.add_argument(
        "--min-viz-width",
        type=int,
        default=150,
        help="Only render visualizations whose target box width is at least this value.",
    )
    parser.add_argument(
        "--min-viz-height",
        type=int,
        default=150,
        help="Only render visualizations whose target box height is at least this value.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\nuscenes_clip_keypoint_visibility_full.jsonl"),
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\nuscenes_clip_keypoint_visibility_full.summary.json"),
        help="Output summary JSON path.",
    )
    parser.add_argument(
        "--viz-dir",
        type=Path,
        default=Path(r"C:\workspace\clip\visualizations\nuscenes_clip_keypoint_visibility_full_min150"),
        help="Visualization output directory.",
    )
    parser.add_argument(
        "--annotation-cache-db",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\cache\nuscenes_sample_annotation.sqlite3"),
        help="SQLite cache for sample_annotation rows.",
    )
    parser.add_argument(
        "--rebuild-annotation-cache",
        action="store_true",
        help="Rebuild the SQLite cache even if it already exists.",
    )
    parser.add_argument(
        "--sample-cache-size",
        type=int,
        default=2048,
        help="LRU cache size for per-sample annotation lists.",
    )
    parser.add_argument(
        "--projected-cache-size",
        type=int,
        default=4096,
        help="LRU cache size for projected per-camera annotation boxes.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print progress every N processed records.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Optional debug cap; 0 means full sweep.",
    )
    parser.add_argument(
        "--use-official-eval-target-filter",
        action="store_true",
        help="Skip target GT outside nuScenes detection ranges or with num_lidar_pts + num_radar_pts == 0.",
    )
    parser.add_argument(
        "--filter-invalid-occluders",
        action="store_true",
        help="Drop invalid projected occluders: depth_center<=0, excessive area, full-image clipping, or no target overlap.",
    )
    parser.add_argument(
        "--max-occluder-area-ratio",
        type=float,
        default=0.85,
        help="When filtering occluders, drop candidate projected boxes larger than this image-area ratio.",
    )
    parser.add_argument(
        "--min-occluder-target-overlap",
        type=float,
        default=1e-6,
        help="When filtering occluders, require intersection over target bbox area to exceed this value.",
    )
    return parser.parse_args()


def iter_manifest_rows(path: Path, category_name: str) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("category_name") != category_name:
                continue
            yield row


def parse_target_bbox(row: dict) -> Optional[List[float]]:
    return nusc_mod.parse_xyxy(row.get("label_bbox_xyxy_in_original")) or nusc_mod.parse_xyxy(row.get("label_bbox_xyxy"))


def parse_crop_box(row: dict) -> Optional[List[float]]:
    return nusc_mod.parse_xyxy(row.get("crop_box_xyxy_in_original")) or nusc_mod.parse_xyxy(row.get("bbox_xyxy"))


def box_size_xy(box_xyxy: Sequence[float]) -> Tuple[float, float]:
    width = max(0.0, float(box_xyxy[2]) - float(box_xyxy[0]))
    height = max(0.0, float(box_xyxy[3]) - float(box_xyxy[1]))
    return width, height


def collect_manifest_targets(args: argparse.Namespace) -> dict:
    sample_data_tokens = set()
    sample_tokens = set()
    eligible_records = 0
    viz_eligible_records = 0

    for row in iter_manifest_rows(args.manifest, args.category):
        eligible_records += 1
        sample_data_tokens.add(row["sample_data_token"])
        sample_tokens.add(row["sample_token"])

        target_bbox = parse_target_bbox(row)
        if target_bbox is None:
            continue
        box_w, box_h = box_size_xy(target_bbox)
        if box_w >= args.min_viz_width and box_h >= args.min_viz_height:
            viz_eligible_records += 1

        if args.max_records > 0 and eligible_records >= args.max_records:
            break

    return {
        "eligible_records": eligible_records,
        "viz_eligible_records": viz_eligible_records,
        "sample_data_tokens": sample_data_tokens,
        "sample_tokens": sample_tokens,
    }


def extract_sample_data_rows(meta_root: Path, wanted_tokens: set[str]) -> Dict[str, dict]:
    found: Dict[str, dict] = {}
    for row in nusc_mod.iter_json_array(meta_root / "sample_data.json"):
        token = row.get("token")
        if token not in wanted_tokens:
            continue
        found[token] = {
            "token": token,
            "ego_pose_token": row["ego_pose_token"],
            "calibrated_sensor_token": row["calibrated_sensor_token"],
            "filename": row["filename"],
            "width": int(row["width"]),
            "height": int(row["height"]),
        }
        if len(found) == len(wanted_tokens):
            break
    return found


def extract_ego_pose_rows(meta_root: Path, wanted_tokens: set[str]) -> Dict[str, dict]:
    found: Dict[str, dict] = {}
    for row in nusc_mod.iter_json_array(meta_root / "ego_pose.json"):
        token = row.get("token")
        if token not in wanted_tokens:
            continue
        found[token] = {
            "token": token,
            "translation": row["translation"],
            "rotation": row["rotation"],
        }
        if len(found) == len(wanted_tokens):
            break
    return found


def annotation_cache_has_required_schema(db_path: Path) -> bool:
    if not db_path.exists():
        return False
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("PRAGMA table_info(sample_annotations)").fetchall()
    except sqlite3.DatabaseError:
        return False
    finally:
        conn.close()
    columns = {row[1] for row in rows}
    return {
        "token",
        "sample_token",
        "instance_token",
        "translation_json",
        "size_json",
        "rotation_json",
        "num_lidar_pts",
        "num_radar_pts",
    }.issubset(columns)


def ensure_annotation_cache(meta_root: Path, db_path: Path, rebuild: bool) -> None:
    if db_path.exists() and not rebuild and annotation_cache_has_required_schema(db_path):
        return

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-200000")
        conn.executescript(
            """
            CREATE TABLE sample_annotations (
                token TEXT PRIMARY KEY,
                sample_token TEXT NOT NULL,
                instance_token TEXT NOT NULL,
                translation_json TEXT NOT NULL,
                size_json TEXT NOT NULL,
                rotation_json TEXT NOT NULL,
                num_lidar_pts INTEGER NOT NULL,
                num_radar_pts INTEGER NOT NULL
            );
            CREATE INDEX idx_sample_annotations_sample_token
            ON sample_annotations(sample_token);
            """
        )

        batch: List[Tuple[str, str, str, str, str, str, int, int]] = []
        inserted = 0
        for ann in nusc_mod.iter_json_array(meta_root / "sample_annotation.json"):
            batch.append(
                (
                    ann["token"],
                    ann["sample_token"],
                    ann["instance_token"],
                    json.dumps(ann["translation"], separators=(",", ":")),
                    json.dumps(ann["size"], separators=(",", ":")),
                    json.dumps(ann["rotation"], separators=(",", ":")),
                    int(ann.get("num_lidar_pts", 0)),
                    int(ann.get("num_radar_pts", 0)),
                )
            )
            if len(batch) >= 4096:
                conn.executemany(
                    """
                    INSERT INTO sample_annotations
                    (
                        token,
                        sample_token,
                        instance_token,
                        translation_json,
                        size_json,
                        rotation_json,
                        num_lidar_pts,
                        num_radar_pts
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
                inserted += len(batch)
                batch.clear()
                if inserted % 50000 == 0:
                    print(f"  cached {inserted} sample_annotation rows")

        if batch:
            conn.executemany(
                """
                INSERT INTO sample_annotations
                (
                    token,
                    sample_token,
                    instance_token,
                    translation_json,
                    size_json,
                    rotation_json,
                    num_lidar_pts,
                    num_radar_pts
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            inserted += len(batch)

        conn.commit()
        print(f"  cached {inserted} sample_annotation rows in {db_path}")
    finally:
        conn.close()


def round_optional_point(point_xy: Optional[Sequence[float]], ndigits: int = 3) -> Optional[List[float]]:
    return clip_mod.round_list(point_xy, ndigits)


def build_projected_boxes(
    annotations: List[dict],
    ego_row: dict,
    calib_row: dict,
    image_size: Tuple[int, int],
    instance_category_names: Dict[str, str],
) -> List[dict]:
    projected_entries: List[dict] = []
    for ann in annotations:
        projected_box = nusc_mod.compute_projected_box(ann, ego_row, calib_row, image_size)
        if projected_box is None:
            continue
        category_name = instance_category_names.get(ann["instance_token"], "unknown")
        projected_box["category_name"] = category_name
        projected_box["num_lidar_pts"] = int(ann.get("num_lidar_pts", 0))
        projected_box["num_radar_pts"] = int(ann.get("num_radar_pts", 0))
        projected_box["center_distance"] = center_distance_xy(ann, ego_row)
        projected_box["eval_class"] = eval_class_from_category(category_name)
        projected_box["official_eval_valid"] = valid_for_official_detection_eval(ann, category_name, ego_row)
        projected_entries.append(projected_box)
    return projected_entries


EVAL_DISTANCE_BY_CLASS = {
    "car": 50.0,
    "truck": 50.0,
    "bus": 50.0,
    "trailer": 50.0,
    "construction_vehicle": 50.0,
    "pedestrian": 40.0,
    "bicycle": 40.0,
    "motorcycle": 40.0,
    "barrier": 30.0,
    "traffic_cone": 30.0,
}


def eval_class_from_category(category_name: Optional[str]) -> Optional[str]:
    if not category_name:
        return None
    if category_name in EVAL_DISTANCE_BY_CLASS:
        return category_name
    if category_name.startswith("vehicle."):
        suffix = category_name.split(".")[-1]
        if suffix in {"car", "truck", "bus", "trailer", "motorcycle"}:
            return suffix
        if suffix == "construction":
            return "construction_vehicle"
    if category_name == "vehicle.construction":
        return "construction_vehicle"
    if category_name.startswith("human.pedestrian"):
        return "pedestrian"
    if category_name == "movable_object.barrier":
        return "barrier"
    if category_name == "movable_object.trafficcone":
        return "traffic_cone"
    if category_name == "vehicle.bicycle":
        return "bicycle"
    return None


def center_distance_xy(ann: dict, ego_row: dict) -> float:
    center = ann.get("translation", [float("inf"), float("inf"), 0.0])
    ego = ego_row.get("translation", [0.0, 0.0, 0.0])
    dx = float(center[0]) - float(ego[0])
    dy = float(center[1]) - float(ego[1])
    return math.sqrt(dx * dx + dy * dy)


def valid_for_official_detection_eval(ann: dict, category_name: Optional[str], ego_row: dict) -> bool:
    if int(ann.get("num_lidar_pts", 0)) + int(ann.get("num_radar_pts", 0)) <= 0:
        return False
    eval_class = eval_class_from_category(category_name)
    max_distance = EVAL_DISTANCE_BY_CLASS.get(eval_class)
    if max_distance is None:
        return False
    return center_distance_xy(ann, ego_row) <= max_distance


def bbox_area(box_xyxy: Sequence[float]) -> float:
    return max(0.0, float(box_xyxy[2]) - float(box_xyxy[0])) * max(0.0, float(box_xyxy[3]) - float(box_xyxy[1]))


def bbox_is_full_image_clip(box_xyxy: Sequence[float], image_size: Tuple[int, int], eps: float = 1e-3) -> bool:
    image_w, image_h = image_size
    return (
        abs(float(box_xyxy[0])) <= eps
        and abs(float(box_xyxy[1])) <= eps
        and abs(float(box_xyxy[2]) - float(image_w)) <= eps
        and abs(float(box_xyxy[3]) - float(image_h)) <= eps
    )


def valid_occluder_candidate(
    candidate: dict,
    target_bbox: Sequence[float],
    image_size: Tuple[int, int],
    max_area_ratio: float,
    min_target_overlap: float,
) -> bool:
    if float(candidate.get("depth_center", 0.0)) <= 0.0:
        return False
    box = candidate["bbox_xyxy"]
    image_area = max(float(image_size[0]) * float(image_size[1]), 1.0)
    if bbox_area(box) / image_area >= max_area_ratio:
        return False
    if bbox_is_full_image_clip(box, image_size):
        return False
    return clip_mod.bbox_intersection_over_target(target_bbox, box) > min_target_overlap


def render_visualization(record: dict, output_path: Path, candidate_occluders: Sequence[dict]) -> None:
    crop_box = record["crop_box_xyxy_in_original"]
    crop_path = clip_mod.to_local_path(record.get("crop_path"))
    original_image_path = clip_mod.to_local_path(record.get("original_image_path"))
    if original_image_path is None:
        return

    image = clip_mod.load_crop_image(crop_path, original_image_path, crop_box)
    draw = ImageDraw.Draw(image)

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

    for candidate in candidate_occluders:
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
            point = clip_mod.template_fallback_point(keypoint_name, crop_box)
        color = BLOCKED_COLOR if status["blocked"] else VISIBLE_COLOR
        x, y = float(point[0]), float(point[1])
        radius = 4
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(0, 0, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def main() -> None:
    args = parse_args()
    meta_root = args.nuscenes_root / args.version

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.viz_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Scanning manifest")
    manifest_stats = collect_manifest_targets(args)
    print(
        "  eligible="
        f"{manifest_stats['eligible_records']}, "
        f"150x150+ visualization targets={manifest_stats['viz_eligible_records']}, "
        f"sample_data={len(manifest_stats['sample_data_tokens'])}, "
        f"samples={len(manifest_stats['sample_tokens'])}"
    )

    print("[2/6] Loading selected metadata")
    sample_data_rows = extract_sample_data_rows(meta_root, manifest_stats["sample_data_tokens"])
    missing_sample_data = manifest_stats["sample_data_tokens"] - set(sample_data_rows)
    if missing_sample_data:
        raise RuntimeError(f"Missing {len(missing_sample_data)} sample_data rows.")

    ego_pose_tokens = {row["ego_pose_token"] for row in sample_data_rows.values()}
    ego_pose_rows = extract_ego_pose_rows(meta_root, ego_pose_tokens)
    missing_ego_pose = ego_pose_tokens - set(ego_pose_rows)
    if missing_ego_pose:
        raise RuntimeError(f"Missing {len(missing_ego_pose)} ego_pose rows.")

    calibrated_sensors = {row["token"]: row for row in nusc_mod.load_json(meta_root / "calibrated_sensor.json")}
    instance_category_names = nusc_mod.load_instance_category_names(meta_root)

    print("[3/6] Preparing sample_annotation cache")
    ensure_annotation_cache(meta_root, args.annotation_cache_db, rebuild=args.rebuild_annotation_cache)

    print("[4/6] Sweeping full manifest")
    annotation_store = AnnotationStore(args.annotation_cache_db)
    sample_cache = LRUCache(args.sample_cache_size)
    projected_cache = LRUCache(args.projected_cache_size)

    processed_count = 0
    visualized_count = 0
    split_counts = Counter()
    camera_counts = Counter()
    positive_counts = Counter()
    occluded_counts = Counter()
    truncated_counts = Counter()
    skipped_counts = Counter()

    try:
        with args.output_jsonl.open("w", encoding="utf-8") as handle:
            for row in iter_manifest_rows(args.manifest, args.category):
                processed_count += 1
                if args.max_records > 0 and processed_count > args.max_records:
                    processed_count -= 1
                    break

                sample_data_row = sample_data_rows.get(row["sample_data_token"])
                if sample_data_row is None:
                    skipped_counts["missing_sample_data"] += 1
                    continue

                ego_row = ego_pose_rows.get(sample_data_row["ego_pose_token"])
                if ego_row is None:
                    skipped_counts["missing_ego_pose"] += 1
                    continue

                calib_row = calibrated_sensors.get(sample_data_row["calibrated_sensor_token"])
                if calib_row is None:
                    skipped_counts["missing_calibrated_sensor"] += 1
                    continue

                crop_box = parse_crop_box(row)
                target_bbox = parse_target_bbox(row)
                if crop_box is None or target_bbox is None:
                    skipped_counts["missing_crop_or_target_bbox"] += 1
                    continue

                sample_token = row["sample_token"]
                annotations = sample_cache.get(sample_token)
                if annotations is None:
                    annotations = annotation_store.load_sample_annotations(sample_token)
                    sample_cache.put(sample_token, annotations)
                annotations = list(annotations)
                if not annotations:
                    skipped_counts["missing_sample_annotations"] += 1
                    continue

                target_ann = None
                for ann in annotations:
                    if ann["token"] == row["sample_annotation_token"]:
                        target_ann = ann
                        break
                if target_ann is None:
                    skipped_counts["missing_target_annotation"] += 1
                    continue
                target_category_name = instance_category_names.get(target_ann["instance_token"], row.get("category_name"))
                if args.use_official_eval_target_filter and not valid_for_official_detection_eval(
                    target_ann,
                    target_category_name,
                    ego_row,
                ):
                    skipped_counts["official_eval_target_filter"] += 1
                    continue

                intrinsic = np.asarray(calib_row["camera_intrinsic"], dtype=np.float64)
                if intrinsic.size == 0:
                    skipped_counts["missing_camera_intrinsic"] += 1
                    continue

                image_size = (sample_data_row["width"], sample_data_row["height"])
                projected_entries = projected_cache.get(row["sample_data_token"])
                if projected_entries is None:
                    projected_entries = build_projected_boxes(
                        annotations=annotations,
                        ego_row=ego_row,
                        calib_row=calib_row,
                        image_size=image_size,
                        instance_category_names=instance_category_names,
                    )
                    projected_cache.put(row["sample_data_token"], projected_entries)
                projected_entries = list(projected_entries)
                candidate_entries_for_occlusion = []
                for candidate in projected_entries:
                    if candidate["annotation_token"] == target_ann["token"]:
                        continue
                    if args.use_official_eval_target_filter and not candidate.get("official_eval_valid", False):
                        continue
                    if args.filter_invalid_occluders and not valid_occluder_candidate(
                        candidate,
                        target_bbox=target_bbox,
                        image_size=image_size,
                        max_area_ratio=args.max_occluder_area_ratio,
                        min_target_overlap=args.min_occluder_target_overlap,
                    ):
                        continue
                    candidate_entries_for_occlusion.append(candidate)

                local_keypoints, normals_local = nusc_mod.build_local_keypoints(target_ann["size"])
                global_keypoints = nusc_mod.box_local_to_global(local_keypoints, target_ann)
                keypoints_camera = nusc_mod.global_to_camera(global_keypoints, ego_row, calib_row)
                keypoints_xy, keypoint_depths = nusc_mod.project_camera_points(keypoints_camera, intrinsic)
                camera_center = nusc_mod.camera_center_global(ego_row, calib_row)
                self_visible_mask = nusc_mod.self_visible_mask(
                    global_keypoints,
                    normals_local,
                    target_ann,
                    camera_center,
                    args.self_visibility_threshold,
                )

                candidate_occluders_for_viz: List[dict] = []
                for candidate in candidate_entries_for_occlusion:
                    overlap = clip_mod.bbox_intersection_over_target(target_bbox, candidate["bbox_xyxy"])
                    if overlap <= 0.0:
                        continue
                    candidate_occluders_for_viz.append(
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

                status_by_name: Dict[str, dict] = {}
                for keypoint_name, point_xy, depth, self_visible in zip(
                    KEYPOINT_NAMES,
                    keypoints_xy,
                    keypoint_depths,
                    self_visible_mask,
                ):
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

                    if not self_visible:
                        viz_point = clip_mod.template_fallback_point(keypoint_name, crop_box)
                    elif not math.isfinite(float(depth)) or abs(float(depth)) <= 1e-4:
                        blocked = 1
                        truncated = 1
                        status = "positive"
                        reason = "projection_invalid"
                        viz_point = clip_mod.template_fallback_point(keypoint_name, crop_box)
                    elif not np.isfinite(point_xy[0]) or not np.isfinite(point_xy[1]):
                        blocked = 1
                        truncated = 1
                        status = "positive"
                        reason = "projection_invalid"
                        viz_point = clip_mod.template_fallback_point(keypoint_name, crop_box)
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
                            for candidate in candidate_entries_for_occlusion:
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
                            viz_point = crop_point
                            if truncated:
                                viz_point = clip_mod.clip_point_to_crop(crop_point, crop_box)

                    if viz_point is None:
                        viz_point = clip_mod.template_fallback_point(keypoint_name, crop_box)

                    status_by_name[keypoint_name] = {
                        "status": status,
                        "reason": reason,
                        "label_mask": 1,
                        "blocked": int(blocked),
                        "occluded_by_other": int(occluded_by_other),
                        "truncated": int(truncated),
                        "image_point_xy": round_optional_point(image_point, 3),
                        "crop_point_xy": round_optional_point(crop_point, 3),
                        "viz_point_xy": round_optional_point(viz_point, 3),
                        "depth_meters": None if not math.isfinite(float(depth)) else round(float(depth), 4),
                        "occluder_annotation_token": occluder_token,
                        "occluder_category_name": occluder_category,
                    }

                label_targets, label_mask, active_labels, ignored_labels = clip_mod.build_label_fields(status_by_name)
                record_id = f"nuscenes::{row['sample_data_token']}__{row['sample_annotation_token']}"
                split = clip_mod.assign_split("nuscenes", record_id, args.val_ratio)

                crop_path = nusc_mod.to_windows_path(row.get("crop_path"))
                original_image_path = nusc_mod.to_windows_path(row.get("source_image_path"))
                if original_image_path is None:
                    original_image_path = str(args.nuscenes_root / sample_data_row["filename"])

                record = {
                    "dataset": "nuscenes",
                    "record_id": record_id,
                    "crop_path": crop_path,
                    "original_image_path": original_image_path,
                    "sample_token": row["sample_token"],
                    "sample_data_token": row["sample_data_token"],
                    "sample_annotation_token": row["sample_annotation_token"],
                    "target_annotation_token": row["sample_annotation_token"],
                    "target_instance_token": row.get("instance_token") or target_ann["instance_token"],
                    "camera_name": row["camera_name"],
                    "category_name": row["category_name"],
                    "visibility_token": row.get("visibility_token"),
                    "target_eval_class": eval_class_from_category(target_category_name),
                    "target_center_distance": round(center_distance_xy(target_ann, ego_row), 4),
                    "target_num_lidar_pts": int(target_ann.get("num_lidar_pts", 0)),
                    "target_num_radar_pts": int(target_ann.get("num_radar_pts", 0)),
                    "crop_box_xyxy_in_original": clip_mod.round_list(crop_box, 2),
                    "target_bbox_xyxy_in_original": clip_mod.round_list(target_bbox, 2),
                    "keypoint_status": status_by_name,
                    "candidate_occluders": candidate_occluders_for_viz,
                    "candidate_occluder_count": len(candidate_occluders_for_viz),
                    "label_targets": label_targets,
                    "label_mask": label_mask,
                    "active_labels": active_labels,
                    "ignored_labels": ignored_labels,
                    "split": split,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                split_counts[split] += 1
                camera_counts[record["camera_name"]] += 1
                for keypoint_name in KEYPOINT_NAMES:
                    label_name = clip_mod.keypoint_label_name(keypoint_name)
                    kp_status = status_by_name[keypoint_name]
                    if kp_status["blocked"]:
                        positive_counts[label_name] += 1
                    if kp_status["occluded_by_other"]:
                        occluded_counts[label_name] += 1
                    if kp_status["truncated"]:
                        truncated_counts[label_name] += 1

                target_box_w, target_box_h = box_size_xy(target_bbox)
                if target_box_w >= args.min_viz_width and target_box_h >= args.min_viz_height:
                    visualized_count += 1
                    file_name = f"{visualized_count:06d}__{record['camera_name']}__{record['sample_annotation_token']}.jpg"
                    render_visualization(record, args.viz_dir / file_name, candidate_occluders_for_viz)

                if processed_count % args.progress_every == 0:
                    print(
                        f"  processed {processed_count}/{manifest_stats['eligible_records']} "
                        f"(visualized={visualized_count})"
                    )
    finally:
        annotation_store.close()

    print("[5/6] Writing summary")
    summary = {
        "annotation_version": "nuscenes_clip_keypoint_visibility_full_v1",
        "label_semantics": "Positive means the keypoint is occluded by another projected object or clipped out of the image/crop.",
        "manifest": str(args.manifest),
        "nuscenes_root": str(args.nuscenes_root),
        "metadata_version": args.version,
        "category": args.category,
        "record_count": processed_count - sum(skipped_counts.values()),
        "processed_manifest_rows": processed_count,
        "skipped_counts": dict(skipped_counts),
        "split_counts": dict(split_counts),
        "camera_counts": dict(camera_counts),
        "positive_counts": dict(positive_counts),
        "occluded_counts": dict(occluded_counts),
        "truncated_counts": dict(truncated_counts),
        "depth_margin_m": args.depth_margin,
        "self_visibility_threshold": args.self_visibility_threshold,
        "use_official_eval_target_filter": bool(args.use_official_eval_target_filter),
        "filter_invalid_occluders": bool(args.filter_invalid_occluders),
        "max_occluder_area_ratio": float(args.max_occluder_area_ratio),
        "min_occluder_target_overlap": float(args.min_occluder_target_overlap),
        "min_viz_width": args.min_viz_width,
        "min_viz_height": args.min_viz_height,
        "visualized_count": visualized_count,
        "annotation_cache_db": str(args.annotation_cache_db),
        "output_jsonl": str(args.output_jsonl),
        "visualizations_dir": str(args.viz_dir),
    }
    args.output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[6/6] Done")
    print(f"Wrote {summary['record_count']} nuScenes records to {args.output_jsonl}")
    print(f"Wrote summary to {args.output_summary}")
    print(f"Rendered {visualized_count} visualizations to {args.viz_dir}")


if __name__ == "__main__":
    main()
