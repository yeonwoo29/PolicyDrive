#!/usr/bin/env python3
"""Generate full-dataset object crops for KITTI cars."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kitti-root",
        type=Path,
        default=Path(r"D:\data\KITTI"),
        help="KITTI root directory containing training/.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(r"D:\data\KITTI\exports\vehicle_keypoint_model_sweep_kitti_car_margin20_full"),
        help="Output export root.",
    )
    parser.add_argument(
        "--bbox-margin-ratio",
        type=float,
        default=0.2,
        help="Extra crop margin ratio around the label bbox.",
    )
    parser.add_argument(
        "--image-quality",
        type=int,
        default=95,
        help="JPEG quality.",
    )
    return parser.parse_args()


def parse_label_line(raw_line: str, line_index: int) -> dict:
    parts = raw_line.split()
    return {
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


def xyxy_to_xywh(box_xyxy: Sequence[float]) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    return [x1, y1, x2 - x1, y2 - y1]


def windows_to_mnt(path: Path) -> str:
    drive = path.drive.rstrip(":").lower()
    rest = path.parts[1:]
    return str(Path("/mnt", drive, *rest)).replace("\\", "/")


def main() -> None:
    args = parse_args()
    image_dir = args.kitti_root / "training" / "image_2"
    label_dir = args.kitti_root / "training" / "label_2"
    crops_dir = args.output_root / "crops" / "car"
    manifest_path = args.output_root / "full_manifest.jsonl"
    summary_path = args.output_root / "full_manifest.summary.json"
    crops_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    per_sample = Counter()
    rows: List[dict] = []

    print("[1/3] Generating KITTI car crops")
    for label_path in sorted(label_dir.glob("*.txt")):
        sample_token = label_path.stem
        image_path = image_dir / f"{sample_token}.png"
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_size = image.size
            for line_index, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
                if not raw_line.strip():
                    continue
                label = parse_label_line(raw_line, line_index)
                if label["class_name"] != "Car":
                    continue

                crop_box = expand_bbox_xyxy(label["bbox_xyxy"], image_size, args.bbox_margin_ratio)
                x1, y1, x2, y2 = [int(round(v)) for v in crop_box]
                crop = image.crop((x1, y1, x2, y2))

                file_name = f"{sample_token}__{line_index:03d}.jpg"
                crop_path = crops_dir / file_name
                crop.save(crop_path, quality=args.image_quality)

                row = {
                    "sample_token": sample_token,
                    "sample_data_token": sample_token,
                    "sample_annotation_token": f"{sample_token}_{line_index:03d}",
                    "instance_token": None,
                    "camera_name": "CAM_FRONT",
                    "category_name": "car",
                    "visibility_token": None,
                    "bbox_xyxy": [round(float(v), 2) for v in crop_box],
                    "bbox_xywh": [round(float(v), 2) for v in xyxy_to_xywh(crop_box)],
                    "label_bbox_xyxy": [round(float(v), 2) for v in label["bbox_xyxy"]],
                    "label_bbox_xywh": [round(float(v), 2) for v in xyxy_to_xywh(label["bbox_xyxy"])],
                    "crop_margin_ratio": args.bbox_margin_ratio,
                    "source_file_name": f"training/image_2/{sample_token}.png",
                    "image_size": [int(image_size[0]), int(image_size[1])],
                    "crop_path": windows_to_mnt(crop_path),
                    "crop_relpath": f"car/{file_name}",
                    "source_image_path": windows_to_mnt(image_path),
                    "kitti_label_path": windows_to_mnt(label_path),
                    "kitti_label_line_index": int(line_index),
                }
                rows.append(row)
                count += 1
                per_sample[sample_token] += 1

                if count % 1000 == 0:
                    print(f"  processed {count} car crops")

    print("[2/3] Writing manifest")
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("[3/3] Writing summary")
    summary = {
        "annotation_version": "kitti_car_crops_full_v1",
        "kitti_root": str(args.kitti_root),
        "output_root": str(args.output_root),
        "bbox_margin_ratio": args.bbox_margin_ratio,
        "record_count": count,
        "sample_count": len(per_sample),
        "manifest_path": str(manifest_path),
        "crops_dir": str(crops_dir),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {count} crops to {crops_dir}")
    print(f"Wrote manifest to {manifest_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
