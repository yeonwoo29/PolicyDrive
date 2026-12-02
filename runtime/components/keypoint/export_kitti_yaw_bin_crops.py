from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

from prepare_kitti_yaw_bins import bin_index_from_deg, bin_meta, parse_label_line


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_KITTI_ROOT = Path(r"D:\data\KITTI")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "kitti_yaw_bins_10deg_crops"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Crop KITTI training objects by 2D bbox and store them under 36 yaw-bin "
            "folders using rotation_y wrapped to [-180, 180)."
        )
    )
    parser.add_argument("--kitti-root", type=Path, default=DEFAULT_KITTI_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--classes",
        default="",
        help="Comma-separated class whitelist. Empty means all classes except DontCare.",
    )
    parser.add_argument(
        "--include-dontcare",
        action="store_true",
        help="Include DontCare rows. By default they are skipped.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing crop files if they already exist.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)


def main():
    args = parse_args()
    kitti_root = args.kitti_root.expanduser().resolve()
    output_dir = ensure_dir(args.output_dir.expanduser().resolve())
    crops_dir = ensure_dir(output_dir / "bins")

    label_dir = kitti_root / "training" / "label_2"
    image_dir = kitti_root / "training" / "image_2"
    if not label_dir.exists():
        raise FileNotFoundError(f"Missing KITTI label dir: {label_dir}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing KITTI image dir: {image_dir}")

    class_filter = {item.strip() for item in args.classes.split(",") if item.strip()}

    total_rows = 0
    saved_rows = 0
    skipped = Counter()
    class_counts = Counter()
    bin_counts = Counter()
    manifest_records = []

    for label_path in sorted(label_dir.glob("*.txt")):
        image_stem = label_path.stem
        image_path = image_dir / f"{image_stem}.png"
        image = cv2.imread(str(image_path))
        if image is None:
            skipped["image_missing"] += 1
            continue
        image_h, image_w = image.shape[:2]

        with label_path.open("r", encoding="utf-8") as handle:
            for line_index, raw_line in enumerate(handle):
                line = raw_line.strip()
                if not line:
                    continue
                total_rows += 1
                ann = parse_label_line(line)
                class_name = ann["class_name"]
                if class_name == "DontCare" and not args.include_dontcare:
                    skipped["DontCare"] += 1
                    continue
                if class_filter and class_name not in class_filter:
                    skipped["class_filtered"] += 1
                    continue

                x1, y1, x2, y2 = ann["bbox"]
                x1_i = max(0, min(image_w, int(round(x1))))
                y1_i = max(0, min(image_h, int(round(y1))))
                x2_i = max(0, min(image_w, int(round(x2))))
                y2_i = max(0, min(image_h, int(round(y2))))
                if x2_i <= x1_i or y2_i <= y1_i:
                    skipped["invalid_bbox"] += 1
                    continue

                rotation_y_rad = ann["rotation_y"]
                rotation_y_deg = rotation_y_rad * 180.0 / 3.141592653589793
                bin_index = bin_index_from_deg(rotation_y_deg)
                meta = bin_meta(bin_index)
                bin_dir = ensure_dir(crops_dir / meta["file_stem"])
                class_token = sanitize_name(class_name)
                crop_name = f"{image_stem}__{line_index:03d}__{class_token}.png"
                crop_path = bin_dir / crop_name

                if crop_path.exists() and not args.overwrite:
                    saved = True
                else:
                    crop = image[y1_i:y2_i, x1_i:x2_i]
                    saved = cv2.imwrite(str(crop_path), crop)
                if not saved:
                    skipped["write_failed"] += 1
                    continue

                saved_rows += 1
                class_counts[class_name] += 1
                bin_counts[bin_index] += 1
                manifest_records.append(
                    {
                        "image_id": image_stem,
                        "image_path": str(image_path),
                        "label_path": str(label_path),
                        "line_index": line_index,
                        "class_name": class_name,
                        "bbox_xyxy": [x1_i, y1_i, x2_i, y2_i],
                        "crop_path": str(crop_path),
                        "crop_size_wh": [x2_i - x1_i, y2_i - y1_i],
                        "rotation_y_rad": rotation_y_rad,
                        "rotation_y_deg": rotation_y_deg,
                        "yaw_bin_index": bin_index,
                        "yaw_bin_label": meta["label"],
                    }
                )

    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in manifest_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    bin_summaries = []
    for idx in range(36):
        meta = bin_meta(idx)
        bin_summaries.append(
            {
                **meta,
                "count": bin_counts[idx],
                "path": str(crops_dir / meta["file_stem"]),
            }
        )

    summary = {
        "kitti_root": str(kitti_root),
        "label_dir": str(label_dir),
        "image_dir": str(image_dir),
        "output_dir": str(output_dir),
        "crop_root": str(crops_dir),
        "manifest_path": str(manifest_path),
        "class_filter": sorted(class_filter),
        "include_dontcare": args.include_dontcare,
        "total_rows_seen": total_rows,
        "total_rows_saved": saved_rows,
        "skipped_counts": dict(skipped),
        "class_counts": dict(class_counts),
        "bins": bin_summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output_dir)
    print(saved_rows)


if __name__ == "__main__":
    main()
