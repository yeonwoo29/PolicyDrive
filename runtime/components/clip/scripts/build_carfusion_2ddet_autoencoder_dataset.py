#!/usr/bin/env python3
r"""Build autoencoder training data from CarFusion GT and 2ddet predictions.

This script:
1. loads cropped CarFusion COCO keypoint annotations,
2. runs the 2ddet crop keypoint model on each crop image,
3. converts both GT and predictions to the 12 semantic keypoints used by the
   autoencoder,
4. writes three JSONL files:
   - input.jsonl : distorted / predicted keypoints
   - label.jsonl : ground-truth keypoints
   - pairs.jsonl : merged training records with split labels

Expected runtime environment:
- Python with torch/cv2 available
- access to the `C:\workspace\keypoint` 2ddet handoff repo
- GPU optional but recommended
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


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


def resolve_path(path: Path | str) -> Path:
    return Path(path).expanduser().resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--carfusion-root",
        type=Path,
        default=Path(r"D:\data\cropped_carfusion"),
        help="Root directory containing train.json, val.json, and images/.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Optional override for crop image root. Defaults to <carfusion-root>/images.",
    )
    parser.add_argument(
        "--keypoint-repo",
        type=Path,
        default=Path(r"C:\workspace\keypoint"),
        help="2ddet crop keypoint repository root.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(r"C:\workspace\keypoint\outputs\carfusion_kpbox_margin_crop_hp_l10_r10_t10_b20\model_best.pth"),
        help="2ddet checkpoint for crop keypoint inference.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\carfusion_2ddet_autoencoder_dataset"),
        help="Directory where input.jsonl, label.jsonl, pairs.jsonl, and summary.json are written.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="carfusion_kpbox_crop_hp",
        help="2ddet dataset name used for decoding.",
    )
    parser.add_argument("--gpus", type=str, default="0", help="CUDA device string. Use -1 for CPU.")
    parser.add_argument("--arch", type=str, default="dla_34")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "val"],
        help="COCO splits to process.",
    )
    parser.add_argument("--limit-per-split", type=int, default=-1, help="Optional sample limit per split for smoke tests.")
    parser.add_argument("--progress-every", type=int, default=500, help="Print progress every N images.")
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def add_keypoint_repo_to_syspath(repo_root: Path) -> None:
    repo_root = resolve_path(repo_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def load_coco_split(path: Path, split: str) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    images_by_id = {int(image["id"]): image for image in payload.get("images", [])}

    samples: List[Dict[str, Any]] = []
    seen_filenames: set[str] = set()
    for ann in payload.get("annotations", []):
        image_info = images_by_id.get(int(ann["image_id"]))
        if image_info is None:
            continue
        file_name = str(image_info["file_name"]).replace("\\", "/")
        if file_name in seen_filenames:
            raise ValueError(f"Duplicate annotation found for crop image: {file_name}")
        seen_filenames.add(file_name)
        if int(ann.get("num_keypoints", 0)) != 12:
            continue
        keypoints = ann.get("keypoints", [])
        if len(keypoints) != 36:
            continue
        samples.append(
            {
                "record_id": file_name,
                "file_name": file_name,
                "split": split,
                "width": int(image_info["width"]),
                "height": int(image_info["height"]),
                "gt_keypoints_carfusion": keypoints,
            }
        )
    samples.sort(key=lambda sample: sample["file_name"])
    return samples


def carfusion_flat_to_points(flat_keypoints: Iterable[float]) -> Tuple[np.ndarray, np.ndarray]:
    array = np.asarray(list(flat_keypoints), dtype=np.float32).reshape(len(CARFUSION_KEYPOINT_NAMES), 3)
    points = array[:, :2]
    visibility = array[:, 2].astype(np.int32)
    return points, visibility


def reorder_points(points_xy: np.ndarray) -> np.ndarray:
    return np.asarray(points_xy[REORDER_TO_AUTOENCODER], dtype=np.float32)


def points_to_named_dict(points_xy: np.ndarray) -> Dict[str, List[float]]:
    return {
        name: [round(float(point[0]), 4), round(float(point[1]), 4)]
        for name, point in zip(AUTOENCODER_KEYPOINT_NAMES, points_xy)
    }


def visibility_to_named_dict(visibility: np.ndarray) -> Dict[str, int]:
    reordered = visibility[REORDER_TO_AUTOENCODER]
    return {name: int(value) for name, value in zip(AUTOENCODER_KEYPOINT_NAMES, reordered)}


def main() -> None:
    args = parse_args()
    carfusion_root = resolve_path(args.carfusion_root)
    image_root = resolve_path(args.image_root) if args.image_root else carfusion_root / "images"
    keypoint_repo = resolve_path(args.keypoint_repo)
    checkpoint = resolve_path(args.checkpoint)
    output_dir = ensure_dir(resolve_path(args.output_dir))

    if not carfusion_root.exists():
        raise FileNotFoundError(f"CarFusion root does not exist: {carfusion_root}")
    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")
    if not keypoint_repo.exists():
        raise FileNotFoundError(f"Keypoint repo does not exist: {keypoint_repo}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")

    add_keypoint_repo_to_syspath(keypoint_repo)
    from handoff_common import detections_to_array, make_detector, select_top_detection, serialize_detections
    from infer_crops import run_detector_with_safe_k

    detector = make_detector(
        checkpoint=checkpoint,
        topk=args.topk,
        gpus=args.gpus,
        dataset=args.dataset,
        arch=args.arch,
    )

    input_path = output_dir / "input.jsonl"
    label_path = output_dir / "label.jsonl"
    pairs_path = output_dir / "pairs.jsonl"

    total_requested = 0
    total_written = 0
    total_missing_images = 0
    total_missing_detections = 0
    total_started = time.time()
    per_split_summary: Dict[str, Dict[str, int]] = {}

    with (
        input_path.open("w", encoding="utf-8") as input_handle,
        label_path.open("w", encoding="utf-8") as label_handle,
        pairs_path.open("w", encoding="utf-8") as pairs_handle,
    ):
        for split in args.splits:
            ann_path = carfusion_root / f"{split}.json"
            if not ann_path.exists():
                raise FileNotFoundError(f"Missing split annotation file: {ann_path}")

            samples = load_coco_split(ann_path, split)
            if args.limit_per_split > 0:
                samples = samples[: args.limit_per_split]
            per_split_summary[split] = {
                "requested": len(samples),
                "written": 0,
                "missing_images": 0,
                "missing_detections": 0,
            }
            total_requested += len(samples)

            for index, sample in enumerate(samples, start=1):
                image_path = image_root / sample["file_name"]
                if not image_path.exists():
                    total_missing_images += 1
                    per_split_summary[split]["missing_images"] += 1
                    continue

                image, ret = run_detector_with_safe_k(detector, image_path)
                detections = detections_to_array(ret["results"].get(1, []))
                kept = select_top_detection(detections)
                if len(kept) == 0:
                    total_missing_detections += 1
                    per_split_summary[split]["missing_detections"] += 1
                    continue

                det = kept[0]
                pred_points_carfusion = det[5:].reshape(len(CARFUSION_KEYPOINT_NAMES), 2)
                gt_points_carfusion, gt_visibility = carfusion_flat_to_points(sample["gt_keypoints_carfusion"])

                pred_points_autoencoder = reorder_points(pred_points_carfusion)
                gt_points_autoencoder = reorder_points(gt_points_carfusion)
                gt_visibility_autoencoder = visibility_to_named_dict(gt_visibility)

                prediction_record = {
                    "record_id": sample["record_id"],
                    "relative_path": sample["file_name"],
                    "image_path": str(image_path),
                    "image_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
                    "split": split,
                    "pred_keypoints": points_to_named_dict(pred_points_autoencoder),
                    "detection_score": round(float(det[4]), 6),
                    "pred_bbox_xyxy": [round(float(value), 4) for value in det[:4]],
                }
                label_record = {
                    "record_id": sample["record_id"],
                    "relative_path": sample["file_name"],
                    "image_path": str(image_path),
                    "image_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
                    "split": split,
                    "gt_keypoints": points_to_named_dict(gt_points_autoencoder),
                    "gt_visibility": gt_visibility_autoencoder,
                }
                pair_record = {
                    **prediction_record,
                    **{key: value for key, value in label_record.items() if key not in prediction_record},
                    "gt_keypoints": label_record["gt_keypoints"],
                    "gt_visibility": label_record["gt_visibility"],
                    "raw_detection": serialize_detections(kept)[0],
                }

                input_handle.write(json.dumps(prediction_record, ensure_ascii=False) + "\n")
                label_handle.write(json.dumps(label_record, ensure_ascii=False) + "\n")
                pairs_handle.write(json.dumps(pair_record, ensure_ascii=False) + "\n")

                total_written += 1
                per_split_summary[split]["written"] += 1

                if args.progress_every > 0 and index % args.progress_every == 0:
                    elapsed = time.time() - total_started
                    print(
                        f"[{split}] processed={index}/{len(samples)} written={per_split_summary[split]['written']} "
                        f"elapsed_sec={elapsed:.1f}",
                        flush=True,
                    )

    summary = {
        "carfusion_root": str(carfusion_root),
        "image_root": str(image_root),
        "keypoint_repo": str(keypoint_repo),
        "checkpoint": str(checkpoint),
        "dataset": args.dataset,
        "gpus": args.gpus,
        "arch": args.arch,
        "topk": args.topk,
        "requested_records": total_requested,
        "written_records": total_written,
        "missing_images": total_missing_images,
        "missing_detections": total_missing_detections,
        "output_files": {
            "input_jsonl": str(input_path),
            "label_jsonl": str(label_path),
            "pairs_jsonl": str(pairs_path),
        },
        "keypoint_orders": {
            "carfusion_order": CARFUSION_KEYPOINT_NAMES,
            "autoencoder_order": AUTOENCODER_KEYPOINT_NAMES,
            "reorder_indices": REORDER_TO_AUTOENCODER,
        },
        "per_split": per_split_summary,
        "elapsed_sec": round(time.time() - total_started, 3),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
