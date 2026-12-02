#!/usr/bin/env python3
"""Generate pseudo keypoint occlusion annotations for nuScenes vehicle crops.

This script samples car crops from the exported nuScenes crop manifest, defines
12 fixed keypoints in the target 3D bounding box, projects them to the camera,
and labels each projected keypoint as occluded when a closer projected 2D box
covers that point.

The output is intentionally pseudo-label quality:
- keypoints are fixed box-relative proxies, not human GT,
- unreliable projections may still require downstream fallback handling,
- occlusion is decided with projected 2D boxes, not exact masks.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw


CAMERA_NAMES = [
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
]

KEYPOINT_NAMES = [
    "Wheel-Front-Right",
    "Wheel-Front-Left",
    "Wheel-Rear-Right",
    "Wheel-Rear-Left",
    "Light-Front-Right",
    "Light-Front-Left",
    "Light-Rear-Right",
    "Light-Rear-Left",
    "Rooftop-Front-Right",
    "Rooftop-Front-Left",
    "Rooftop-Rear-Right",
    "Rooftop-Rear-Left",
]

LABEL_NAMES = [
    "wheel_front_right_occluded",
    "wheel_front_left_occluded",
    "wheel_rear_right_occluded",
    "wheel_rear_left_occluded",
    "light_front_right_occluded",
    "light_front_left_occluded",
    "light_rear_right_occluded",
    "light_rear_left_occluded",
    "roof_front_right_occluded",
    "roof_front_left_occluded",
    "roof_rear_right_occluded",
    "roof_rear_left_occluded",
]

KEYPOINT_SPECS = [
    {"name": KEYPOINT_NAMES[0], "kind": "wheel", "xyz": (+0.28, -0.50, -0.48), "normal": (+1.0, -1.0, 0.0)},
    {"name": KEYPOINT_NAMES[1], "kind": "wheel", "xyz": (+0.28, +0.50, -0.48), "normal": (+1.0, +1.0, 0.0)},
    {"name": KEYPOINT_NAMES[2], "kind": "wheel", "xyz": (-0.28, -0.50, -0.48), "normal": (-1.0, -1.0, 0.0)},
    {"name": KEYPOINT_NAMES[3], "kind": "wheel", "xyz": (-0.28, +0.50, -0.48), "normal": (-1.0, +1.0, 0.0)},
    {"name": KEYPOINT_NAMES[4], "kind": "light", "xyz": (+0.48, -0.40, -0.10), "normal": (+1.0, -1.0, 0.0)},
    {"name": KEYPOINT_NAMES[5], "kind": "light", "xyz": (+0.48, +0.40, -0.10), "normal": (+1.0, +1.0, 0.0)},
    {"name": KEYPOINT_NAMES[6], "kind": "light", "xyz": (-0.48, -0.40, -0.10), "normal": (-1.0, -1.0, 0.0)},
    {"name": KEYPOINT_NAMES[7], "kind": "light", "xyz": (-0.48, +0.40, -0.10), "normal": (-1.0, +1.0, 0.0)},
    {"name": KEYPOINT_NAMES[8], "kind": "roof", "xyz": (+0.30, -0.32, +0.50), "normal": (+1.0, -1.0, +1.0)},
    {"name": KEYPOINT_NAMES[9], "kind": "roof", "xyz": (+0.30, +0.32, +0.50), "normal": (+1.0, +1.0, +1.0)},
    {"name": KEYPOINT_NAMES[10], "kind": "roof", "xyz": (-0.30, -0.32, +0.50), "normal": (-1.0, -1.0, +1.0)},
    {"name": KEYPOINT_NAMES[11], "kind": "roof", "xyz": (-0.30, +0.32, +0.50), "normal": (-1.0, +1.0, +1.0)},
]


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
        "--count",
        type=int,
        default=1000,
        help="Number of sampled crop records to annotate.",
    )
    parser.add_argument(
        "--category",
        type=str,
        default="car",
        help="Target category_name in the crop manifest.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=13,
        help="Random seed used for per-camera reservoir sampling.",
    )
    parser.add_argument(
        "--min-box-width",
        type=float,
        default=40.0,
        help="Minimum target 2D box width in pixels.",
    )
    parser.add_argument(
        "--min-box-height",
        type=float,
        default=40.0,
        help="Minimum target 2D box height in pixels.",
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
        help="Dot-product threshold for rejecting self-hidden keypoints.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\vehicle_keypoint_occlusion_1000.jsonl"),
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\vehicle_keypoint_occlusion_1000.summary.json"),
        help="Output summary JSON path.",
    )
    parser.add_argument(
        "--viz-dir",
        type=Path,
        default=Path(r"C:\workspace\clip\visualizations\vehicle_keypoint_occlusion_1000"),
        help="Directory for optional visualizations.",
    )
    parser.add_argument(
        "--viz-count",
        type=int,
        default=64,
        help="Number of crop visualizations to render.",
    )
    return parser.parse_args()


def iter_json_array(path: Path, chunk_size: int = 1 << 20) -> Iterator[dict]:
    """Yield objects from a large top-level JSON array without loading it fully."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as handle:
        buffer = ""
        pos = 0
        started = False
        while True:
            if pos >= len(buffer):
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                buffer = buffer[pos:] + chunk
                pos = 0

            if not started:
                while True:
                    if pos >= len(buffer):
                        chunk = handle.read(chunk_size)
                        if not chunk:
                            return
                        buffer += chunk
                        continue
                    if buffer[pos].isspace():
                        pos += 1
                        continue
                    if buffer[pos] != "[":
                        raise ValueError(f"{path} is not a JSON array.")
                    pos += 1
                    started = True
                    break

            while True:
                while True:
                    if pos >= len(buffer):
                        chunk = handle.read(chunk_size)
                        if not chunk:
                            return
                        buffer = buffer[pos:] + chunk
                        pos = 0
                        continue
                    char = buffer[pos]
                    if char.isspace() or char == ",":
                        pos += 1
                        continue
                    if char == "]":
                        return
                    break

                try:
                    item, next_pos = decoder.raw_decode(buffer, pos)
                except json.JSONDecodeError:
                    chunk = handle.read(chunk_size)
                    if not chunk:
                        raise
                    buffer = buffer[pos:] + chunk
                    pos = 0
                    continue

                yield item
                pos = next_pos

                if pos > chunk_size:
                    buffer = buffer[pos:]
                    pos = 0


def load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def to_windows_path(path_value: Optional[str]) -> Optional[str]:
    if not path_value:
        return path_value
    if path_value.startswith("/mnt/") and len(path_value) > 6:
        parts = PurePosixPath(path_value).parts
        drive = parts[2].upper() + ":"
        rest = parts[3:]
        return str(Path(drive + "\\", *rest))
    return path_value


def parse_xyxy(value: object) -> Optional[List[float]]:
    if value is None:
        return None
    if isinstance(value, list):
        return [float(v) for v in value]
    if isinstance(value, tuple):
        return [float(v) for v in value]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(stripped)
        return [float(v) for v in parsed]
    raise TypeError(f"Unsupported bbox format: {type(value)!r}")


def xyxy_to_xywh(box: Sequence[float]) -> List[float]:
    return [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])]


def extract_box_size_from_row(row: dict) -> Tuple[float, float]:
    if "label_bbox_width" in row and "label_bbox_height" in row:
        return float(row.get("label_bbox_width", 0.0) or 0.0), float(row.get("label_bbox_height", 0.0) or 0.0)
    label_bbox_xywh = parse_xyxy(row.get("label_bbox_xywh"))
    if label_bbox_xywh is not None and len(label_bbox_xywh) >= 4:
        return float(label_bbox_xywh[2]), float(label_bbox_xywh[3])
    label_bbox_xyxy = parse_xyxy(row.get("label_bbox_xyxy"))
    if label_bbox_xyxy is not None:
        return float(label_bbox_xyxy[2] - label_bbox_xyxy[0]), float(label_bbox_xyxy[3] - label_bbox_xyxy[1])
    return 0.0, 0.0


def round_list(values: Optional[Sequence[float]], ndigits: int = 4) -> Optional[List[float]]:
    if values is None:
        return None
    return [round(float(v), ndigits) for v in values]


def round_point(point: Optional[Sequence[float]], ndigits: int = 3) -> Optional[List[float]]:
    if point is None:
        return None
    return [round(float(point[0]), ndigits), round(float(point[1]), ndigits)]


def compute_camera_quotas(count: int) -> Dict[str, int]:
    base = count // len(CAMERA_NAMES)
    remainder = count % len(CAMERA_NAMES)
    quotas = {}
    for idx, camera_name in enumerate(CAMERA_NAMES):
        quotas[camera_name] = base + (1 if idx < remainder else 0)
    return quotas


def select_manifest_rows(args: argparse.Namespace) -> List[dict]:
    quotas = compute_camera_quotas(args.count)
    reservoirs: Dict[str, List[dict]] = {camera_name: [] for camera_name in CAMERA_NAMES}
    seen = Counter()
    rng = random.Random(args.seed)

    with args.manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("category_name") != args.category:
                continue
            camera_name = row.get("camera_name")
            if camera_name not in quotas:
                continue
            width, height = extract_box_size_from_row(row)
            if width < args.min_box_width or height < args.min_box_height:
                continue

            seen[camera_name] += 1
            reservoir = reservoirs[camera_name]
            quota = quotas[camera_name]

            if len(reservoir) < quota:
                reservoir.append(row)
                continue

            replace_idx = rng.randint(0, seen[camera_name] - 1)
            if replace_idx < quota:
                reservoir[replace_idx] = row

    rows: List[dict] = []
    for camera_name in CAMERA_NAMES:
        rows.extend(reservoirs[camera_name])
    rows.sort(key=lambda item: (item.get("camera_name", ""), item.get("sample_data_token", ""), item.get("sample_annotation_token", "")))
    return rows


def load_instance_category_names(meta_root: Path) -> Dict[str, str]:
    category_rows = load_json(meta_root / "category.json")
    instance_rows = load_json(meta_root / "instance.json")
    category_names = {row["token"]: row["name"] for row in category_rows}
    return {row["token"]: category_names.get(row["category_token"], "unknown") for row in instance_rows}


def extract_rows_by_token(path: Path, wanted_tokens: set) -> Dict[str, dict]:
    found = {}
    for row in iter_json_array(path):
        token = row.get("token")
        if token in wanted_tokens:
            found[token] = row
            if len(found) == len(wanted_tokens):
                break
    return found


def extract_sample_annotations(path: Path, wanted_sample_tokens: set) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in iter_json_array(path):
        sample_token = row.get("sample_token")
        if sample_token in wanted_sample_tokens:
            grouped[sample_token].append(row)
    return grouped


def quat_to_rotmat(quat_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0:
        raise ValueError("Quaternion has zero norm.")
    w /= norm
    x /= norm
    y /= norm
    z /= norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def box_local_to_global(points_local: np.ndarray, ann_row: dict) -> np.ndarray:
    rotation = quat_to_rotmat(ann_row["rotation"])
    translation = np.asarray(ann_row["translation"], dtype=np.float64)
    return (rotation @ points_local.T).T + translation


def build_local_keypoints(size_wlh: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    width, length, height = [float(v) for v in size_wlh]
    points = []
    normals = []
    for spec in KEYPOINT_SPECS:
        sx, sy, sz = spec["xyz"]
        nx, ny, nz = spec["normal"]
        points.append([sx * length, sy * width, sz * height])
        normal_local = np.asarray([nx, ny, nz], dtype=np.float64)
        normal_norm = np.linalg.norm(normal_local)
        normals.append((normal_local / normal_norm).tolist())
    return np.asarray(points, dtype=np.float64), np.asarray(normals, dtype=np.float64)


def build_box_corners_local(size_wlh: Sequence[float]) -> np.ndarray:
    width, length, height = [float(v) for v in size_wlh]
    x_corners = np.array([+length / 2, +length / 2, +length / 2, +length / 2, -length / 2, -length / 2, -length / 2, -length / 2])
    y_corners = np.array([+width / 2, -width / 2, -width / 2, +width / 2, +width / 2, -width / 2, -width / 2, +width / 2])
    z_corners = np.array([+height / 2, +height / 2, -height / 2, -height / 2, +height / 2, +height / 2, -height / 2, -height / 2])
    return np.stack([x_corners, y_corners, z_corners], axis=1).astype(np.float64)


def camera_center_global(ego_row: dict, calib_row: dict) -> np.ndarray:
    ego_rot = quat_to_rotmat(ego_row["rotation"])
    ego_t = np.asarray(ego_row["translation"], dtype=np.float64)
    sensor_t = np.asarray(calib_row["translation"], dtype=np.float64)
    return ego_rot @ sensor_t + ego_t


def global_to_camera(points_global: np.ndarray, ego_row: dict, calib_row: dict) -> np.ndarray:
    ego_rot = quat_to_rotmat(ego_row["rotation"])
    ego_t = np.asarray(ego_row["translation"], dtype=np.float64)
    sensor_rot = quat_to_rotmat(calib_row["rotation"])
    sensor_t = np.asarray(calib_row["translation"], dtype=np.float64)

    points_ego = (ego_rot.T @ (points_global - ego_t).T).T
    points_cam = (sensor_rot.T @ (points_ego - sensor_t).T).T
    return points_cam


def project_camera_points(points_cam: np.ndarray, intrinsic: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    depths = points_cam[:, 2].copy()
    projected = np.full((points_cam.shape[0], 2), np.nan, dtype=np.float64)
    valid = np.abs(depths) > 1e-4
    if np.any(valid):
        uvw = (intrinsic @ points_cam[valid].T).T
        projected[valid, 0] = uvw[:, 0] / uvw[:, 2]
        projected[valid, 1] = uvw[:, 1] / uvw[:, 2]
    return projected, depths


def compute_projected_box(
    ann_row: dict,
    ego_row: dict,
    calib_row: dict,
    image_size: Tuple[int, int],
) -> Optional[dict]:
    intrinsic = np.asarray(calib_row["camera_intrinsic"], dtype=np.float64)
    if intrinsic.size == 0:
        return None

    corners_local = build_box_corners_local(ann_row["size"])
    corners_global = box_local_to_global(corners_local, ann_row)
    corners_cam = global_to_camera(corners_global, ego_row, calib_row)
    corners_xy, corner_depths = project_camera_points(corners_cam, intrinsic)
    valid = np.isfinite(corners_xy[:, 0]) & np.isfinite(corners_xy[:, 1])
    valid_depths = corner_depths[corner_depths > 1e-4]
    if valid.sum() < 4 or valid_depths.size == 0:
        return None

    image_w, image_h = image_size
    x1 = float(np.clip(np.nanmin(corners_xy[valid, 0]), 0.0, image_w))
    y1 = float(np.clip(np.nanmin(corners_xy[valid, 1]), 0.0, image_h))
    x2 = float(np.clip(np.nanmax(corners_xy[valid, 0]), 0.0, image_w))
    y2 = float(np.clip(np.nanmax(corners_xy[valid, 1]), 0.0, image_h))
    if x2 <= x1 or y2 <= y1:
        return None

    center_global = np.asarray(ann_row["translation"], dtype=np.float64)[None, :]
    center_cam = global_to_camera(center_global, ego_row, calib_row)[0]

    return {
        "annotation_token": ann_row["token"],
        "instance_token": ann_row["instance_token"],
        "sample_token": ann_row["sample_token"],
        "bbox_xyxy": [x1, y1, x2, y2],
        "depth_near": float(valid_depths.min()),
        "depth_center": float(center_cam[2]),
    }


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


def self_visible_mask(
    keypoints_global: np.ndarray,
    normals_local: np.ndarray,
    ann_row: dict,
    camera_center: np.ndarray,
    threshold: float,
) -> List[bool]:
    ann_rot = quat_to_rotmat(ann_row["rotation"])
    normals_global = (ann_rot @ normals_local.T).T
    visibility = []
    for point_global, normal_global in zip(keypoints_global, normals_global):
        to_camera = camera_center - point_global
        norm = np.linalg.norm(to_camera)
        if norm <= 1e-6:
            visibility.append(False)
            continue
        direction = to_camera / norm
        visibility.append(float(np.dot(normal_global, direction)) > threshold)
    return visibility


def serialize_point_list(points: np.ndarray, ndigits: int = 4) -> List[List[float]]:
    return [[round(float(point[0]), ndigits), round(float(point[1]), ndigits), round(float(point[2]), ndigits)] for point in points]


def load_crop_image(crop_path: Optional[str], image_path: Path, crop_box_xyxy: Sequence[float]) -> Image.Image:
    if crop_path:
        crop_path_obj = Path(crop_path)
        if crop_path_obj.exists():
            return Image.open(crop_path_obj).convert("RGB")
    image = Image.open(image_path).convert("RGB")
    x1, y1, x2, y2 = [int(round(v)) for v in crop_box_xyxy]
    return image.crop((x1, y1, x2, y2))


def visualize_record(record: dict, image_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    crop_box = record["crop_box_xyxy_in_original"]
    crop_path = to_windows_path(record.get("crop_path"))
    image = load_crop_image(crop_path, image_path, crop_box)
    draw = ImageDraw.Draw(image)

    for candidate in record.get("candidate_occluders", []):
        bbox = candidate["bbox_xyxy"]
        rel = [
            bbox[0] - crop_box[0],
            bbox[1] - crop_box[1],
            bbox[2] - crop_box[0],
            bbox[3] - crop_box[1],
        ]
        draw.rectangle(rel, outline=(255, 170, 0), width=1)

    target_bbox = record["target_bbox_xyxy_in_original"]
    draw.rectangle(
        [
            target_bbox[0] - crop_box[0],
            target_bbox[1] - crop_box[1],
            target_bbox[2] - crop_box[0],
            target_bbox[3] - crop_box[1],
        ],
        outline=(0, 255, 255),
        width=2,
    )

    for idx, point in enumerate(record["keypoints_2d_crop"]):
        debug = record["proxy_debug"][idx]
        if point is None:
            continue
        x, y = point
        if record["valid_mask"][idx] == 0:
            color = (160, 160, 160)
        elif record["occluded"][idx] == 1:
            color = (255, 64, 64)
        else:
            color = (80, 220, 80)
        radius = 4
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(0, 0, 0))
        draw.text((x + 4, y - 10), str(idx), fill=color)
        if debug["occluder_annotation_token"]:
            draw.text((x + 4, y + 4), "occ", fill=(255, 170, 0))

    image.save(output_path)


def main() -> None:
    args = parse_args()

    meta_root = args.nuscenes_root / args.version
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.viz_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Selecting {args.count} manifest rows from {args.manifest}")
    selected_rows = select_manifest_rows(args)
    if not selected_rows:
        raise RuntimeError("No eligible manifest rows were selected.")
    print(f"Selected {len(selected_rows)} rows across cameras: {dict(Counter(row['camera_name'] for row in selected_rows))}")

    sample_data_tokens = {row["sample_data_token"] for row in selected_rows}
    sample_tokens = {row["sample_token"] for row in selected_rows}
    target_annotation_tokens = {row["sample_annotation_token"] for row in selected_rows}

    print("[2/7] Loading small lookup tables")
    calibrated_sensors = {row["token"]: row for row in load_json(meta_root / "calibrated_sensor.json")}
    instance_category_names = load_instance_category_names(meta_root)

    print("[3/7] Extracting selected sample_data rows")
    sample_data_rows = extract_rows_by_token(meta_root / "sample_data.json", sample_data_tokens)
    missing_sample_data = sample_data_tokens - set(sample_data_rows)
    if missing_sample_data:
        raise RuntimeError(f"Missing {len(missing_sample_data)} sample_data rows.")

    ego_pose_tokens = {row["ego_pose_token"] for row in sample_data_rows.values()}

    print("[4/7] Extracting selected ego_pose rows")
    ego_pose_rows = extract_rows_by_token(meta_root / "ego_pose.json", ego_pose_tokens)
    missing_ego = ego_pose_tokens - set(ego_pose_rows)
    if missing_ego:
        raise RuntimeError(f"Missing {len(missing_ego)} ego_pose rows.")

    print("[5/7] Extracting sample annotations for selected samples")
    annotations_by_sample = extract_sample_annotations(meta_root / "sample_annotation.json", sample_tokens)
    target_annotation_rows = {}
    for ann_list in annotations_by_sample.values():
        for ann in ann_list:
            token = ann["token"]
            if token in target_annotation_tokens:
                target_annotation_rows[token] = ann
    missing_targets = target_annotation_tokens - set(target_annotation_rows)
    if missing_targets:
        raise RuntimeError(f"Missing {len(missing_targets)} target sample_annotation rows.")

    projected_ann_cache: Dict[str, List[dict]] = {}
    output_records = []
    skipped_rows = []

    print("[6/7] Generating pseudo keypoint occlusion annotations")
    for index, row in enumerate(selected_rows, start=1):
        sample_data_row = sample_data_rows[row["sample_data_token"]]
        ego_row = ego_pose_rows[sample_data_row["ego_pose_token"]]
        calib_row = calibrated_sensors[sample_data_row["calibrated_sensor_token"]]
        target_ann = target_annotation_rows[row["sample_annotation_token"]]

        image_path = args.nuscenes_root / sample_data_row["filename"]
        image_size = (int(sample_data_row["width"]), int(sample_data_row["height"]))
        crop_box_xyxy = parse_xyxy(row.get("crop_box_xyxy_in_original")) or parse_xyxy(row.get("bbox_xyxy"))
        target_bbox_xyxy = parse_xyxy(row.get("label_bbox_xyxy_in_original")) or parse_xyxy(row.get("label_bbox_xyxy"))
        if crop_box_xyxy is None or target_bbox_xyxy is None:
            skipped_rows.append({"record_id": row.get("record_id"), "reason": "missing_crop_or_target_bbox"})
            continue

        if row["sample_data_token"] not in projected_ann_cache:
            projected_list = []
            for ann in annotations_by_sample.get(row["sample_token"], []):
                projected_box = compute_projected_box(ann, ego_row, calib_row, image_size)
                if projected_box is None:
                    continue
                projected_box["category_name"] = instance_category_names.get(ann["instance_token"], "unknown")
                projected_list.append(projected_box)
            projected_ann_cache[row["sample_data_token"]] = projected_list

        local_keypoints, _local_normals = build_local_keypoints(target_ann["size"])
        global_keypoints = box_local_to_global(local_keypoints, target_ann)

        intrinsic = np.asarray(calib_row["camera_intrinsic"], dtype=np.float64)
        if intrinsic.size == 0:
            skipped_rows.append({"record_id": row.get("record_id"), "reason": "missing_camera_intrinsic"})
            continue

        keypoints_cam = global_to_camera(global_keypoints, ego_row, calib_row)
        keypoints_xy, keypoint_depths = project_camera_points(keypoints_cam, intrinsic)

        projected_target_box = None
        for candidate in projected_ann_cache[row["sample_data_token"]]:
            if candidate["annotation_token"] == target_ann["token"]:
                projected_target_box = candidate
                break

        keypoints_2d_image: List[Optional[List[float]]] = []
        keypoints_2d_crop: List[Optional[List[float]]] = []
        valid_mask: List[int] = []
        occluded: List[int] = []
        occluder_tokens: List[Optional[str]] = []
        occluder_categories: List[Optional[str]] = []
        proxy_debug: List[dict] = []

        candidates_for_debug = []
        for candidate in projected_ann_cache[row["sample_data_token"]]:
            if candidate["annotation_token"] == target_ann["token"]:
                continue
            overlap = bbox_intersection_over_target(target_bbox_xyxy, candidate["bbox_xyxy"])
            if overlap <= 0.0:
                continue
            candidates_for_debug.append(
                {
                    "annotation_token": candidate["annotation_token"],
                    "category_name": candidate["category_name"],
                    "bbox_xyxy": round_list(candidate["bbox_xyxy"], 2),
                    "depth_near": round(float(candidate["depth_near"]), 4),
                    "depth_center": round(float(candidate["depth_center"]), 4),
                    "intersection_over_target_area": round(overlap, 4),
                }
            )

        for kp_idx, (xy, depth) in enumerate(zip(keypoints_xy, keypoint_depths)):
            image_point = None
            crop_point = None
            status = "negative"
            reason = "visible"
            occ_token = None
            occ_category = None
            is_valid = True
            is_occluded = False

            if not math.isfinite(depth) or abs(depth) <= 1e-4:
                is_valid = False
                status = "ignore"
                reason = "projection_invalid"
            elif not np.isfinite(xy[0]) or not np.isfinite(xy[1]):
                is_valid = False
                status = "ignore"
                reason = "projection_invalid"
            else:
                image_point = [float(xy[0]), float(xy[1])]
                crop_point = [float(xy[0] - crop_box_xyxy[0]), float(xy[1] - crop_box_xyxy[1])]
                if depth <= 1e-4:
                    is_valid = False
                    status = "ignore"
                    reason = "behind_camera"
                elif xy[0] < 0.0 or xy[0] > image_size[0] or xy[1] < 0.0 or xy[1] > image_size[1]:
                    is_valid = False
                    status = "ignore"
                    reason = "outside_image"
                elif (
                    crop_point[0] < 0.0
                    or crop_point[0] > (crop_box_xyxy[2] - crop_box_xyxy[0])
                    or crop_point[1] < 0.0
                    or crop_point[1] > (crop_box_xyxy[3] - crop_box_xyxy[1])
                ):
                    is_valid = False
                    status = "ignore"
                    reason = "outside_crop"

            if is_valid and image_point is not None:
                best_candidate = None
                best_depth = float("inf")
                for candidate in projected_ann_cache[row["sample_data_token"]]:
                    if candidate["annotation_token"] == target_ann["token"]:
                        continue
                    bbox = candidate["bbox_xyxy"]
                    if not point_in_box(image_point, bbox):
                        continue
                    if candidate["depth_near"] + args.depth_margin >= depth:
                        continue
                    if candidate["depth_near"] < best_depth:
                        best_candidate = candidate
                        best_depth = candidate["depth_near"]

                if best_candidate is not None:
                    is_occluded = True
                    status = "positive"
                    reason = "covered_by_closer_object"
                    occ_token = best_candidate["annotation_token"]
                    occ_category = best_candidate["category_name"]
                else:
                    status = "negative"
                    reason = "visible"

            keypoints_2d_image.append(round_point(image_point))
            keypoints_2d_crop.append(round_point(crop_point))
            valid_mask.append(1 if is_valid else 0)
            occluded.append(1 if (is_valid and is_occluded) else 0)
            occluder_tokens.append(occ_token)
            occluder_categories.append(occ_category)
            proxy_debug.append(
                {
                    "keypoint_id": kp_idx,
                    "keypoint_name": KEYPOINT_NAMES[kp_idx],
                    "status": status,
                    "reason": reason,
                    "depth_meters": None if not math.isfinite(depth) else round(float(depth), 4),
                    "image_point_xy": round_point(image_point),
                    "crop_point_xy": round_point(crop_point),
                    "occluder_annotation_token": occ_token,
                    "occluder_category_name": occ_category,
                }
            )

        record = {
            "record_id": row.get("record_id") or f"{row['sample_data_token']}__{row['sample_annotation_token']}",
            "sample_token": row["sample_token"],
            "sample_data_token": row["sample_data_token"],
            "sample_annotation_token": row["sample_annotation_token"],
            "target_instance_token": row.get("target_instance_token") or row.get("instance_token") or target_ann["instance_token"],
            "camera_name": row["camera_name"],
            "category_name": row["category_name"],
            "visibility_token": row.get("visibility_token"),
            "crop_path": to_windows_path(row.get("crop_path")),
            "original_image_path": str(image_path),
            "crop_box_xyxy_in_original": round_list(crop_box_xyxy, 2),
            "target_bbox_xyxy_in_original": round_list(target_bbox_xyxy, 2),
            "crop_box_xywh_in_original": round_list(xyxy_to_xywh(crop_box_xyxy), 2),
            "target_bbox_xywh_in_original": round_list(xyxy_to_xywh(target_bbox_xyxy), 2),
            "image_width": image_size[0],
            "image_height": image_size[1],
            "target_box_3d": {
                "translation": round_list(target_ann["translation"], 4),
                "size_wlh": round_list(target_ann["size"], 4),
                "rotation_wxyz": round_list(target_ann["rotation"], 6),
            },
            "keypoints_3d_local": serialize_point_list(local_keypoints, ndigits=4),
            "keypoints_3d_global": serialize_point_list(global_keypoints, ndigits=4),
            "keypoints_2d_image": keypoints_2d_image,
            "keypoints_2d_crop": keypoints_2d_crop,
            "keypoint_depths_m": [None if not math.isfinite(v) else round(float(v), 4) for v in keypoint_depths],
            "self_visible_mask": [1 for _ in KEYPOINT_NAMES],
            "valid_mask": valid_mask,
            "occluded": occluded,
            "occluded_indices": [idx for idx, value in enumerate(occluded) if value == 1],
            "occluder_tokens": occluder_tokens,
            "occluder_categories": occluder_categories,
            "proxy_debug": proxy_debug,
            "candidate_occluders": candidates_for_debug,
            "candidate_occluder_count": len(candidates_for_debug),
            "target_depth_meters": None if projected_target_box is None else round(float(projected_target_box["depth_center"]), 4),
            "target_near_depth_meters": None if projected_target_box is None else round(float(projected_target_box["depth_near"]), 4),
            "projected_target_bbox_xyxy": None if projected_target_box is None else round_list(projected_target_box["bbox_xyxy"], 2),
        }
        output_records.append(record)

        if index % 100 == 0:
            print(f"  processed {index}/{len(selected_rows)} rows")

    print("[7/7] Writing outputs")
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for record in output_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    for viz_index, record in enumerate(output_records[: args.viz_count], start=1):
        image_path = Path(record["original_image_path"])
        file_name = f"{viz_index:04d}__{record['camera_name']}__{record['record_id']}.jpg"
        visualize_record(record, image_path, args.viz_dir / file_name)

    positive_counts = Counter()
    valid_counts = Counter()
    invalid_counts = Counter()
    camera_counts = Counter(record["camera_name"] for record in output_records)

    for record in output_records:
        for idx, label_name in enumerate(LABEL_NAMES):
            if record["occluded"][idx] == 1:
                positive_counts[label_name] += 1
            if record["valid_mask"][idx] == 1:
                valid_counts[label_name] += 1
            else:
                invalid_counts[label_name] += 1

    summary = {
        "annotation_version": "nuscene_box_proxy_keypoint_occlusion_v1",
        "input_manifest": str(args.manifest),
        "nuscenes_root": str(args.nuscenes_root),
        "metadata_version": args.version,
        "requested_count": args.count,
        "selected_count": len(selected_rows),
        "written_count": len(output_records),
        "seed": args.seed,
        "target_category": args.category,
        "camera_quotas": compute_camera_quotas(args.count),
        "camera_counts": dict(camera_counts),
        "keypoint_id_to_name": {idx: name for idx, name in enumerate(KEYPOINT_NAMES)},
        "label_names": LABEL_NAMES,
        "depth_margin_m": args.depth_margin,
        "self_visibility_threshold": args.self_visibility_threshold,
        "self_hidden_policy": "not applied; points remain available for downstream labeling",
        "min_target_box_width": args.min_box_width,
        "min_target_box_height": args.min_box_height,
        "positive_counts": dict(positive_counts),
        "valid_counts": dict(valid_counts),
        "invalid_counts": dict(invalid_counts),
        "mean_valid_keypoints_per_record": round(float(np.mean([sum(record["valid_mask"]) for record in output_records])) if output_records else 0.0, 4),
        "mean_occluded_keypoints_per_record": round(float(np.mean([sum(record["occluded"]) for record in output_records])) if output_records else 0.0, 4),
        "output_jsonl": str(args.output_jsonl),
        "visualizations_dir": str(args.viz_dir),
        "visualization_count": min(args.viz_count, len(output_records)),
        "skipped_rows": skipped_rows[:100],
        "skipped_row_count": len(skipped_rows),
    }
    with args.output_summary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Wrote {len(output_records)} records to {args.output_jsonl}")
    print(f"Wrote summary to {args.output_summary}")
    print(f"Wrote {min(args.viz_count, len(output_records))} visualizations to {args.viz_dir}")


if __name__ == "__main__":
    main()
