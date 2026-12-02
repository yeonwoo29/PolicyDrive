from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_KITTI_ROOT = Path(r"D:\data\KITTI")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "kitti_yaw_bins_10deg"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Split KITTI training label_2 annotations into 36 yaw bins of 10 degrees "
            "using rotation_y wrapped to [-180, 180)."
        )
    )
    parser.add_argument("--kitti-root", type=Path, default=DEFAULT_KITTI_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--include-dontcare",
        action="store_true",
        help="Include DontCare rows. By default they are skipped.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def wrap_deg(deg: float) -> float:
    wrapped = ((deg + 180.0) % 360.0) - 180.0
    if wrapped == 180.0:
        return -180.0
    return wrapped


def bin_index_from_deg(deg: float) -> int:
    wrapped = wrap_deg(deg)
    idx = int(math.floor((wrapped + 180.0) / 10.0))
    return min(max(idx, 0), 35)


def bin_meta(idx: int) -> dict:
    start = -180 + idx * 10
    end = start + 10
    return {
        "bin_index": idx,
        "start_deg_inclusive": start,
        "end_deg_exclusive": end,
        "label": f"[{start}, {end})",
        "file_stem": f"bin_{idx:02d}_{start:+04d}_{end:+04d}".replace("+", "p").replace("-", "m"),
    }


def parse_label_line(line: str) -> dict:
    parts = line.strip().split()
    if len(parts) != 15:
        raise ValueError(f"Expected 15 fields, got {len(parts)}: {line}")
    return {
        "class_name": parts[0],
        "truncation": float(parts[1]),
        "occlusion": int(float(parts[2])),
        "alpha": float(parts[3]),
        "bbox": [float(v) for v in parts[4:8]],
        "dimensions_hwl": [float(v) for v in parts[8:11]],
        "location_xyz": [float(v) for v in parts[11:14]],
        "rotation_y": float(parts[14]),
    }


def main():
    args = parse_args()
    kitti_root = args.kitti_root.expanduser().resolve()
    output_dir = ensure_dir(args.output_dir.expanduser().resolve())
    bins_dir = ensure_dir(output_dir / "bins")
    label_dir = kitti_root / "training" / "label_2"
    image_dir = kitti_root / "training" / "image_2"

    if not label_dir.exists():
        raise FileNotFoundError(f"Missing KITTI label dir: {label_dir}")

    bin_records = {idx: [] for idx in range(36)}
    class_counter = Counter()
    class_counter_by_bin = {idx: Counter() for idx in range(36)}
    skipped_counter = Counter()
    total_rows = 0
    saved_rows = 0

    for label_path in sorted(label_dir.glob("*.txt")):
        image_stem = label_path.stem
        image_path = image_dir / f"{image_stem}.png"
        with label_path.open("r", encoding="utf-8") as handle:
            for line_index, raw_line in enumerate(handle):
                line = raw_line.strip()
                if not line:
                    continue
                total_rows += 1
                ann = parse_label_line(line)
                if ann["class_name"] == "DontCare" and not args.include_dontcare:
                    skipped_counter["DontCare"] += 1
                    continue

                rotation_y_rad = ann["rotation_y"]
                rotation_y_deg = math.degrees(rotation_y_rad)
                rotation_y_deg_wrapped = wrap_deg(rotation_y_deg)
                idx = bin_index_from_deg(rotation_y_deg)
                meta = bin_meta(idx)
                record = {
                    "image_id": image_stem,
                    "image_path": str(image_path),
                    "label_path": str(label_path),
                    "line_index": line_index,
                    "class_name": ann["class_name"],
                    "truncation": ann["truncation"],
                    "occlusion": ann["occlusion"],
                    "alpha_rad": ann["alpha"],
                    "alpha_deg": math.degrees(ann["alpha"]),
                    "bbox_xyxy": ann["bbox"],
                    "dimensions_hwl": ann["dimensions_hwl"],
                    "location_xyz": ann["location_xyz"],
                    "rotation_y_rad": rotation_y_rad,
                    "rotation_y_deg": rotation_y_deg,
                    "rotation_y_deg_wrapped": rotation_y_deg_wrapped,
                    "yaw_bin_index": idx,
                    "yaw_bin_label": meta["label"],
                }
                bin_records[idx].append(record)
                class_counter[ann["class_name"]] += 1
                class_counter_by_bin[idx][ann["class_name"]] += 1
                saved_rows += 1

    bin_summaries = []
    for idx in range(36):
        meta = bin_meta(idx)
        bin_path = bins_dir / f"{meta['file_stem']}.jsonl"
        with bin_path.open("w", encoding="utf-8") as handle:
            for record in bin_records[idx]:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        bin_summaries.append(
            {
                **meta,
                "count": len(bin_records[idx]),
                "class_counts": dict(class_counter_by_bin[idx]),
                "path": str(bin_path),
            }
        )

    summary = {
        "kitti_root": str(kitti_root),
        "label_dir": str(label_dir),
        "image_dir": str(image_dir),
        "output_dir": str(output_dir),
        "binning_target": "rotation_y",
        "range_deg": [-180, 180],
        "bin_size_deg": 10,
        "num_bins": 36,
        "wrap_rule": "rotation_y is wrapped to [-180, 180) before binning",
        "include_dontcare": args.include_dontcare,
        "total_rows_seen": total_rows,
        "total_rows_saved": saved_rows,
        "skipped_counts": dict(skipped_counter),
        "class_counts": dict(class_counter),
        "bins": bin_summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "bin_definitions.json").write_text(
        json.dumps([bin_meta(idx) for idx in range(36)], indent=2), encoding="utf-8"
    )

    print(output_dir)
    print(saved_rows)


if __name__ == "__main__":
    main()
