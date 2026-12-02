#!/usr/bin/env python3
"""Project template 3D keypoints from KITTI 3D boxes onto cropped vehicle images.

This script reads a KITTI crop manifest, loads each target object's 3D box from
`label_2` plus `calib/P2`, places the user-provided template keypoints inside
the 3D box, projects them to image space, and renders crop visualizations.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


KP_TEMPLATE: Dict[str, Tuple[float, float, float]] = {
    # Pull wheel and rooftop points slightly toward the box interior so their
    # projections sit a bit above/below the box edges in the crop.
    "Wheel-Front-Right": (+0.42, -0.41, +0.35),
    "Wheel-Front-Left": (-0.42, -0.41, +0.35),
    "Wheel-Rear-Right": (+0.42, -0.41, -0.35),
    "Wheel-Rear-Left": (-0.42, -0.41, -0.35),
    "Light-Front-Right": (+0.38, -0.12, +0.48),
    "Light-Front-Left": (-0.38, -0.12, +0.48),
    "Light-Rear-Right": (+0.38, -0.12, -0.48),
    "Light-Rear-Left": (-0.38, -0.12, -0.48),
    "Rooftop-Front-Right": (+0.30, +0.45, +0.18),
    "Rooftop-Front-Left": (-0.30, +0.45, +0.18),
    "Rooftop-Rear-Right": (+0.30, +0.45, -0.18),
    "Rooftop-Rear-Left": (-0.30, +0.45, -0.18),
}

KEYPOINT_NAMES = list(KP_TEMPLATE.keys())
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
    "Wheel": (255, 150, 0),
    "Light": (0, 220, 255),
    "Rooftop": (80, 255, 80),
}
BOX_EDGE_COLOR = (255, 210, 0)
TARGET_BBOX_COLOR = (0, 255, 255)
TEXT_BG_COLOR = (0, 0, 0)

# KITTI standard local-object convention used here:
# - local +x = vehicle front,
# - local +y = down,
# - local +z = vehicle left.
# The user template uses:
# - x = right, y = up, z = front.
# Therefore: front -> local +x, right -> local -z, up -> local -y.

BOX_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"D:\data\KITTI\exports\vehicle_keypoint_model_sweep_kitti_car_margin20_100\sample_100_manifest.jsonl"),
        help="KITTI crop manifest JSONL.",
    )
    parser.add_argument(
        "--kitti-root",
        type=Path,
        default=Path(r"D:\data\KITTI"),
        help="KITTI root containing training/ and testing/.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="Maximum number of manifest rows to process.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\kitti_template_keypoints_100.jsonl"),
        help="Output JSONL file.",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\kitti_template_keypoints_100.summary.json"),
        help="Output summary JSON file.",
    )
    parser.add_argument(
        "--viz-dir",
        type=Path,
        default=Path(r"C:\workspace\clip\visualizations\kitti_template_keypoints_100"),
        help="Directory for per-crop visualizations.",
    )
    parser.add_argument(
        "--contact-sheet",
        type=Path,
        default=Path(r"C:\workspace\clip\visualizations\kitti_template_keypoints_100_contact_sheet.jpg"),
        help="Output path for an optional contact sheet of all rendered crops.",
    )
    parser.add_argument(
        "--point-radius",
        type=int,
        default=4,
        help="Keypoint circle radius in pixels.",
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=12,
        help="Preferred font size for keypoint tags.",
    )
    parser.add_argument(
        "--min-viz-width",
        type=int,
        default=0,
        help="Only render crop visualizations whose width is at least this value.",
    )
    parser.add_argument(
        "--min-viz-height",
        type=int,
        default=0,
        help="Only render crop visualizations whose height is at least this value.",
    )
    return parser.parse_args()


def to_windows_path(path_value: Optional[str]) -> Optional[str]:
    if not path_value:
        return path_value
    if path_value.startswith("/mnt/") and len(path_value) > 6:
        parts = PurePosixPath(path_value).parts
        drive = parts[2].upper() + ":"
        return str(Path(f"{drive}\\", *parts[3:]))
    return path_value


def load_manifest_rows(path: Path, count: int) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= count:
                break
    return rows


def parse_kitti_calib(path: Path) -> Dict[str, np.ndarray]:
    matrices: Dict[str, np.ndarray] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if ":" not in line:
                continue
            key, values = line.split(":", 1)
            matrix = np.asarray([float(token) for token in values.strip().split()], dtype=np.float64)
            matrices[key] = matrix
    return matrices


def parse_kitti_label_line(path: Path, line_index: int) -> dict:
    parts = path.read_text(encoding="utf-8").splitlines()[line_index].split()
    return {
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


def rot_y(rotation_y: float) -> np.ndarray:
    cos_v = math.cos(rotation_y)
    sin_v = math.sin(rotation_y)
    return np.array(
        [
            [cos_v, 0.0, sin_v],
            [0.0, 1.0, 0.0],
            [-sin_v, 0.0, cos_v],
        ],
        dtype=np.float64,
    )


def project_points(P: np.ndarray, points_camera: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    depths = points_camera[:, 2].copy()
    projected = np.full((points_camera.shape[0], 2), np.nan, dtype=np.float64)
    valid = depths > 1e-6
    if np.any(valid):
        homog = np.concatenate([points_camera[valid], np.ones((int(valid.sum()), 1), dtype=np.float64)], axis=1)
        uvw = (P @ homog.T).T
        projected[valid, 0] = uvw[:, 0] / uvw[:, 2]
        projected[valid, 1] = uvw[:, 1] / uvw[:, 2]
    return projected, depths


def round_list(values: Optional[Sequence[float]], ndigits: int = 4) -> Optional[List[float]]:
    if values is None:
        return None
    return [round(float(v), ndigits) for v in values]


def round_points(points: np.ndarray, ndigits: int = 4) -> List[List[float]]:
    return [[round(float(v), ndigits) for v in point] for point in points]


def round_optional_points(points: Iterable[Optional[Sequence[float]]], ndigits: int = 3) -> List[Optional[List[float]]]:
    rounded: List[Optional[List[float]]] = []
    for point in points:
        if point is None:
            rounded.append(None)
        else:
            rounded.append([round(float(point[0]), ndigits), round(float(point[1]), ndigits)])
    return rounded


def build_template_points_local(height: float, width: float, length: float) -> np.ndarray:
    points = []
    for name in KEYPOINT_NAMES:
        right, up, front = KP_TEMPLATE[name]
        local_x = front * length
        local_y = -up * height
        local_z = -right * width
        points.append([local_x, local_y, local_z])
    return np.asarray(points, dtype=np.float64)


def build_box_corners_local(height: float, width: float, length: float) -> np.ndarray:
    half_l = length / 2.0
    half_h = height / 2.0
    half_w = width / 2.0
    return np.asarray(
        [
            [+half_l, -half_h, +half_w],
            [+half_l, -half_h, -half_w],
            [+half_l, +half_h, -half_w],
            [+half_l, +half_h, +half_w],
            [-half_l, -half_h, +half_w],
            [-half_l, -half_h, -half_w],
            [-half_l, +half_h, -half_w],
            [-half_l, +half_h, +half_w],
        ],
        dtype=np.float64,
    )


def camera_centered_box_transform(
    points_local: np.ndarray,
    location_bottom_camera: Sequence[float],
    height: float,
    rotation_y_value: float,
) -> np.ndarray:
    center = np.asarray(location_bottom_camera, dtype=np.float64)
    center[1] -= height / 2.0
    rotated = (rot_y(rotation_y_value) @ points_local.T).T
    return rotated + center


def load_crop_image(row: dict) -> Image.Image:
    crop_path_value = to_windows_path(row.get("crop_path"))
    if crop_path_value:
        crop_path = Path(crop_path_value)
        if crop_path.exists():
            return Image.open(crop_path).convert("RGB")

    image_path_value = to_windows_path(row.get("source_image_path"))
    if not image_path_value:
        raise FileNotFoundError(f"Missing crop_path and source_image_path for {row.get('sample_annotation_token')}")
    image = Image.open(Path(image_path_value)).convert("RGB")
    x1, y1, x2, y2 = [int(round(v)) for v in row["bbox_xyxy"]]
    return image.crop((x1, y1, x2, y2))


def choose_keypoint_color(name: str) -> Tuple[int, int, int]:
    prefix = name.split("-", 1)[0]
    return KEYPOINT_COLORS[prefix]


def load_font(font_size: int) -> ImageFont.ImageFont:
    for font_name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_box_edges(
    draw: ImageDraw.ImageDraw,
    corners_crop_xy: List[Optional[Sequence[float]]],
    line_width: int = 2,
) -> None:
    for start_idx, end_idx in BOX_EDGES:
        start_point = corners_crop_xy[start_idx]
        end_point = corners_crop_xy[end_idx]
        if start_point is None or end_point is None:
            continue
        draw.line((start_point[0], start_point[1], end_point[0], end_point[1]), fill=BOX_EDGE_COLOR, width=line_width)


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


def visualize_record(
    row: dict,
    record: dict,
    output_path: Path,
    point_radius: int,
    font_size: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = load_crop_image(row)
    draw = ImageDraw.Draw(image)
    font = load_font(font_size)
    crop_box = row["bbox_xyxy"]
    label_box = row["label_bbox_xyxy"]

    draw.rectangle(
        [
            label_box[0] - crop_box[0],
            label_box[1] - crop_box[1],
            label_box[2] - crop_box[0],
            label_box[3] - crop_box[1],
        ],
        outline=TARGET_BBOX_COLOR,
        width=2,
    )

    draw_box_edges(draw, record["box_corners_2d_crop"], line_width=2)

    for name, point, valid in zip(KEYPOINT_NAMES, record["keypoints_2d_crop"], record["inside_crop_mask"]):
        if point is None or not valid:
            continue
        color = choose_keypoint_color(name)
        x, y = float(point[0]), float(point[1])
        draw.ellipse(
            (x - point_radius, y - point_radius, x + point_radius, y + point_radius),
            fill=color,
            outline=(0, 0, 0),
        )
        draw_label_with_background(draw, (x + 5, y - 12), KEYPOINT_ABBREVIATIONS[name], fill=color, font=font)

    image.save(output_path)


def crop_size_from_box(crop_box: Sequence[float]) -> Tuple[int, int]:
    width = max(0.0, float(crop_box[2]) - float(crop_box[0]))
    height = max(0.0, float(crop_box[3]) - float(crop_box[1]))
    return int(round(width)), int(round(height))


def make_contact_sheet(image_paths: Sequence[Path], output_path: Path, thumb_size: Tuple[int, int] = (280, 180), columns: int = 5) -> None:
    if not image_paths:
        return

    thumbs = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        thumb = image.copy()
        thumb.thumbnail(thumb_size)
        canvas = Image.new("RGB", thumb_size, color=(24, 24, 24))
        offset_x = (thumb_size[0] - thumb.width) // 2
        offset_y = (thumb_size[1] - thumb.height) // 2
        canvas.paste(thumb, (offset_x, offset_y))
        thumbs.append(canvas)

    rows = int(math.ceil(len(thumbs) / columns))
    sheet = Image.new("RGB", (thumb_size[0] * columns, thumb_size[1] * rows), color=(12, 12, 12))
    for index, thumb in enumerate(thumbs):
        grid_x = (index % columns) * thumb_size[0]
        grid_y = (index // columns) * thumb_size[1]
        sheet.paste(thumb, (grid_x, grid_y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.viz_dir.mkdir(parents=True, exist_ok=True)
    args.contact_sheet.parent.mkdir(parents=True, exist_ok=True)

    rows = load_manifest_rows(args.manifest, args.count)
    if not rows:
        raise RuntimeError(f"No rows found in {args.manifest}")

    output_records: List[dict] = []
    viz_paths: List[Path] = []
    visualized_count = 0

    print(f"[1/3] Processing {len(rows)} KITTI crops from {args.manifest}")
    for index, row in enumerate(rows, start=1):
        sample_token = row["sample_token"]
        label_path = Path(to_windows_path(row["kitti_label_path"]))
        calib_path = args.kitti_root / "training" / "calib" / f"{sample_token}.txt"

        label = parse_kitti_label_line(label_path, int(row["kitti_label_line_index"]))
        calib = parse_kitti_calib(calib_path)
        P2 = calib["P2"].reshape(3, 4)
        height = float(label["height"])
        width = float(label["width"])
        length = float(label["length"])
        location_bottom_camera = label["location_bottom_camera"]
        rotation_y_value = float(label["rotation_y"])

        keypoints_local = build_template_points_local(height, width, length)
        keypoints_camera = camera_centered_box_transform(keypoints_local, location_bottom_camera, height, rotation_y_value)
        keypoints_2d_image, keypoint_depths = project_points(P2, keypoints_camera)

        box_corners_local = build_box_corners_local(height, width, length)
        box_corners_camera = camera_centered_box_transform(box_corners_local, location_bottom_camera, height, rotation_y_value)
        box_corners_2d_image, box_corner_depths = project_points(P2, box_corners_camera)

        crop_box = [float(v) for v in row["bbox_xyxy"]]
        image_size = row.get("image_size", [None, None])
        image_w = float(image_size[0]) if image_size and image_size[0] is not None else None
        image_h = float(image_size[1]) if image_size and image_size[1] is not None else None

        keypoints_2d_image_list: List[Optional[List[float]]] = []
        keypoints_2d_crop_list: List[Optional[List[float]]] = []
        valid_mask: List[int] = []
        inside_crop_mask: List[int] = []

        for point, depth in zip(keypoints_2d_image, keypoint_depths):
            valid = (
                math.isfinite(float(depth))
                and float(depth) > 1e-6
                and np.isfinite(point[0])
                and np.isfinite(point[1])
                and (image_w is None or 0.0 <= float(point[0]) <= image_w)
                and (image_h is None or 0.0 <= float(point[1]) <= image_h)
            )
            if not valid:
                keypoints_2d_image_list.append(None)
                keypoints_2d_crop_list.append(None)
                valid_mask.append(0)
                inside_crop_mask.append(0)
                continue

            crop_point = [float(point[0] - crop_box[0]), float(point[1] - crop_box[1])]
            inside_crop = (
                0.0 <= crop_point[0] <= (crop_box[2] - crop_box[0])
                and 0.0 <= crop_point[1] <= (crop_box[3] - crop_box[1])
            )

            keypoints_2d_image_list.append([float(point[0]), float(point[1])])
            keypoints_2d_crop_list.append(crop_point)
            valid_mask.append(1)
            inside_crop_mask.append(1 if inside_crop else 0)

        box_corners_2d_image_list: List[Optional[List[float]]] = []
        box_corners_2d_crop_list: List[Optional[List[float]]] = []
        for point, depth in zip(box_corners_2d_image, box_corner_depths):
            valid = (
                math.isfinite(float(depth))
                and float(depth) > 1e-6
                and np.isfinite(point[0])
                and np.isfinite(point[1])
            )
            if not valid:
                box_corners_2d_image_list.append(None)
                box_corners_2d_crop_list.append(None)
                continue
            box_corners_2d_image_list.append([float(point[0]), float(point[1])])
            box_corners_2d_crop_list.append([float(point[0] - crop_box[0]), float(point[1] - crop_box[1])])

        record = {
            "sample_token": sample_token,
            "sample_annotation_token": row["sample_annotation_token"],
            "crop_path": row.get("crop_path"),
            "source_image_path": row.get("source_image_path"),
            "crop_box_xyxy_in_original": round_list(crop_box, 2),
            "label_bbox_xyxy_in_original": round_list(label["bbox_xyxy"], 2),
            "dimensions_hwl": [round(height, 4), round(width, 4), round(length, 4)],
            "location_bottom_camera_xyz": round_list(location_bottom_camera, 4),
            "box_center_camera_xyz": round_list([location_bottom_camera[0], location_bottom_camera[1] - height / 2.0, location_bottom_camera[2]], 4),
            "rotation_y": round(rotation_y_value, 6),
            "template_keypoints_xyz_normalized": {
                name: [round(float(v), 4) for v in KP_TEMPLATE[name]]
                for name in KEYPOINT_NAMES
            },
            "keypoints_3d_local_camera_axes_xyz": {
                name: round_list(point, 4)
                for name, point in zip(KEYPOINT_NAMES, keypoints_local)
            },
            "keypoints_3d_camera_xyz": {
                name: round_list(point, 4)
                for name, point in zip(KEYPOINT_NAMES, keypoints_camera)
            },
            "keypoints_2d_image": {
                name: round_list(point, 3) if point is not None else None
                for name, point in zip(KEYPOINT_NAMES, keypoints_2d_image_list)
            },
            "keypoints_2d_crop": {
                name: round_list(point, 3) if point is not None else None
                for name, point in zip(KEYPOINT_NAMES, keypoints_2d_crop_list)
            },
            "keypoint_depths": {
                name: round(float(depth), 4)
                for name, depth in zip(KEYPOINT_NAMES, keypoint_depths)
            },
            "valid_mask": {
                name: int(value)
                for name, value in zip(KEYPOINT_NAMES, valid_mask)
            },
            "inside_crop_mask": {
                name: int(value)
                for name, value in zip(KEYPOINT_NAMES, inside_crop_mask)
            },
            "box_corners_3d_camera_xyz": round_points(box_corners_camera),
            "box_corners_2d_image": round_optional_points(box_corners_2d_image_list),
            "box_corners_2d_crop": round_optional_points(box_corners_2d_crop_list),
        }
        output_records.append(record)

        viz_record = {
            "keypoints_2d_crop": [record["keypoints_2d_crop"][name] for name in KEYPOINT_NAMES],
            "inside_crop_mask": [record["inside_crop_mask"][name] for name in KEYPOINT_NAMES],
            "box_corners_2d_crop": record["box_corners_2d_crop"],
        }
        crop_width, crop_height = crop_size_from_box(crop_box)
        if crop_width >= args.min_viz_width and crop_height >= args.min_viz_height:
            output_path = args.viz_dir / f"{index - 1:03d}__{row['sample_annotation_token']}.jpg"
            visualize_record(row, viz_record, output_path, point_radius=args.point_radius, font_size=args.font_size)
            viz_paths.append(output_path)
            visualized_count += 1

        if index % 20 == 0 or index == len(rows):
            print(f"  rendered {index}/{len(rows)}")

    print(f"[2/3] Writing JSONL to {args.output_jsonl}")
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for record in output_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "manifest": str(args.manifest),
        "kitti_root": str(args.kitti_root),
        "processed": len(output_records),
        "visualized": visualized_count,
        "visualizations_dir": str(args.viz_dir),
        "contact_sheet": str(args.contact_sheet),
        "min_viz_width": args.min_viz_width,
        "min_viz_height": args.min_viz_height,
        "valid_keypoints_total": int(sum(sum(record["valid_mask"].values()) for record in output_records)),
        "inside_crop_keypoints_total": int(sum(sum(record["inside_crop_mask"].values()) for record in output_records)),
        "keypoints_per_object": len(KEYPOINT_NAMES),
        "template_axes": {
            "template_x": "vehicle right",
            "template_y": "vehicle up",
            "template_z": "vehicle front",
        },
        "kitti_local_axes": {
            "local_x": "vehicle front",
            "local_y": "camera down",
            "local_z": "vehicle left",
        },
        "mapping_used": {
            "front_to_local_x": True,
            "right_to_negative_local_z": True,
            "up_to_negative_local_y": True,
        },
    }
    args.output_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[3/3] Building contact sheet at {args.contact_sheet}")
    make_contact_sheet(viz_paths, args.contact_sheet)
    print("Done.")


if __name__ == "__main__":
    main()
