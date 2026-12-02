from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from handoff_common import KEYPOINT_NAMES, resolve_path  # noqa: E402
from two_stage_keypoint import TwoStageCarPoseDetector  # noqa: E402


DEFAULT_BBOX_CHECKPOINT = (
    REPO_ROOT
    / "outputs"
    / "carfusion_nusc_bbox_to_kp_full_continue_20260509_ctdet"
    / "model_best.pth"
)
DEFAULT_KEYPOINT_CHECKPOINT = (
    REPO_ROOT
    / "outputs"
    / "carfusion_nusc_bbox_to_kp_full_continue_20260509_multi_pose"
    / "model_best.pth"
)
DEFAULT_MANIFEST = Path("/data/nuscene/exports/vehicle_crops_trainval_6view_manifest.jsonl")
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "nuscenes_bbox_keypoint_inference"


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(
        description=(
            "Run best ctdet bbox inference on nuScenes images and then run the best "
            "crop keypoint model on the detector boxes. No GT fallback is used."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / timestamp)
    parser.add_argument("--bbox-checkpoint", type=Path, default=DEFAULT_BBOX_CHECKPOINT)
    parser.add_argument("--keypoint-checkpoint", type=Path, default=DEFAULT_KEYPOINT_CHECKPOINT)
    parser.add_argument("--category", default="car", help="nuScenes category to select from the manifest. Use 'all' to disable filtering.")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=-1)
    parser.add_argument("--max-detections", type=int, default=50)
    parser.add_argument("--stage1-score-thresh", type=float, default=0.05)
    parser.add_argument("--stage2-score-thresh", type=float, default=0.05)
    parser.add_argument("--crop-margin", type=float, default=0.1)
    parser.add_argument("--progress-interval", type=int, default=100)
    parser.add_argument("--save-image-list", action="store_true")
    return parser.parse_args()


def ensure_dir(path: Path | str) -> Path:
    directory = resolve_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def xyxy_to_xywh(box: list[float] | np.ndarray) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def rounded_box(box: list[float] | np.ndarray) -> list[float]:
    return [round(float(v), 3) for v in box]


def keypoints_from_detection(detection: np.ndarray | None) -> tuple[list[list[float]] | None, list[dict]]:
    if detection is None:
        return None, []
    keypoints = detection[5:].reshape(-1, 2)
    keypoints_xy = [[round(float(x), 3), round(float(y), 3)] for x, y in keypoints]
    named = [
        {"name": name, "x": xy[0], "y": xy[1]}
        for name, xy in zip(KEYPOINT_NAMES, keypoints_xy)
    ]
    return keypoints_xy, named


def load_nuscenes_images(manifest_path: Path, category: str) -> list[dict]:
    images: dict[str, dict] = {}
    category_counts: dict[str, int] = defaultdict(int)
    selected_rows = 0
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            category_name = str(row.get("category_name", ""))
            category_counts[category_name] += 1
            if category != "all" and category_name != category:
                continue
            selected_rows += 1
            source_image_path = row.get("source_image_path")
            sample_data_token = row.get("sample_data_token")
            if not source_image_path or not sample_data_token:
                continue
            record = images.get(sample_data_token)
            if record is None:
                record = {
                    "sample_token": row.get("sample_token"),
                    "sample_data_token": sample_data_token,
                    "camera_name": row.get("camera_name"),
                    "source_file_name": row.get("source_file_name"),
                    "source_image_path": source_image_path,
                    "image_size": row.get("image_size"),
                    "manifest_line_numbers": [],
                    "manifest_annotation_tokens": [],
                    "manifest_instance_tokens": [],
                    "manifest_categories": defaultdict(int),
                }
                images[sample_data_token] = record
            record["manifest_line_numbers"].append(line_number)
            record["manifest_annotation_tokens"].append(row.get("sample_annotation_token"))
            record["manifest_instance_tokens"].append(row.get("instance_token"))
            record["manifest_categories"][category_name] += 1

    output = []
    for record in images.values():
        record["manifest_categories"] = dict(record["manifest_categories"])
        record["manifest_object_count"] = len(record["manifest_annotation_tokens"])
        output.append(record)
    output.sort(key=lambda item: (str(item.get("sample_token")), str(item.get("camera_name")), str(item.get("sample_data_token"))))
    return output, dict(category_counts), selected_rows


def image_payload(record: dict, image: np.ndarray | None, error: str | None = None) -> dict:
    payload = {
        "sample_token": record.get("sample_token"),
        "sample_data_token": record.get("sample_data_token"),
        "camera_name": record.get("camera_name"),
        "source_file_name": record.get("source_file_name"),
        "source_image_path": record.get("source_image_path"),
        "image_size": {
            "width": int(image.shape[1]) if image is not None else None,
            "height": int(image.shape[0]) if image is not None else None,
        },
        "manifest_object_count": int(record.get("manifest_object_count", 0)),
        "manifest_annotation_tokens": record.get("manifest_annotation_tokens", []),
        "manifest_instance_tokens": record.get("manifest_instance_tokens", []),
        "manifest_categories": record.get("manifest_categories", {}),
    }
    if error is not None:
        payload["error"] = error
    return payload


def main() -> None:
    args = parse_args()
    manifest_path = resolve_path(args.manifest)
    output_dir = ensure_dir(args.output_dir)
    bbox_checkpoint = resolve_path(args.bbox_checkpoint)
    keypoint_checkpoint = resolve_path(args.keypoint_checkpoint)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest does not exist: {manifest_path}")
    if not bbox_checkpoint.exists():
        raise FileNotFoundError(f"Bbox checkpoint does not exist: {bbox_checkpoint}")
    if not keypoint_checkpoint.exists():
        raise FileNotFoundError(f"Keypoint checkpoint does not exist: {keypoint_checkpoint}")

    category = args.category if args.category == "all" else args.category.strip()
    image_records, category_counts, selected_manifest_rows = load_nuscenes_images(manifest_path, category=category)
    if args.max_images > 0:
        image_records = image_records[: args.max_images]

    bbox_path = output_dir / "nuscenes_bbox_predictions.jsonl"
    keypoint_path = output_dir / "nuscenes_bbox_keypoint_predictions.jsonl"
    image_list_path = output_dir / "nuscenes_inference_images.txt"

    if args.save_image_list:
        with image_list_path.open("w", encoding="utf-8") as handle:
            for record in image_records:
                handle.write(str(record["source_image_path"]) + "\n")

    detector = TwoStageCarPoseDetector(
        bbox_checkpoint=bbox_checkpoint,
        keypoint_checkpoint=keypoint_checkpoint,
        topk=args.topk,
        gpus=args.gpus,
        arch=args.arch,
        crop_margin=args.crop_margin,
        stage1_score_thresh=args.stage1_score_thresh,
        stage2_score_thresh=args.stage2_score_thresh,
        max_detections=args.max_detections,
        final_bbox_source="stage1",
    )

    summary = {
        "dataset": "nuscenes",
        "allow_gt_fallback": False,
        "manifest": str(manifest_path),
        "category_filter": category,
        "category_counts": category_counts,
        "selected_manifest_rows": selected_manifest_rows,
        "num_unique_images": len(image_records),
        "bbox_checkpoint": str(bbox_checkpoint),
        "keypoint_checkpoint": str(keypoint_checkpoint),
        "arch": args.arch,
        "topk": args.topk,
        "max_detections": args.max_detections,
        "stage1_score_thresh": args.stage1_score_thresh,
        "stage2_score_thresh": args.stage2_score_thresh,
        "crop_margin": args.crop_margin,
        "bbox_predictions_path": str(bbox_path),
        "bbox_keypoint_predictions_path": str(keypoint_path),
        "image_list_path": str(image_list_path) if args.save_image_list else None,
        "processed_images": 0,
        "missing_images": 0,
        "images_with_bbox": 0,
        "images_with_keypoints": 0,
        "total_bbox_detections": 0,
        "total_keypoint_detections": 0,
    }

    with bbox_path.open("w", encoding="utf-8") as bbox_handle, keypoint_path.open("w", encoding="utf-8") as keypoint_handle:
        for index, record in enumerate(image_records, start=1):
            source_image_path = resolve_path(record["source_image_path"])
            image = cv2.imread(str(source_image_path))
            if image is None:
                payload = image_payload(record, image=None, error="image_not_found_or_unreadable")
                bbox_handle.write(json.dumps({**payload, "detections": []}) + "\n")
                keypoint_handle.write(json.dumps({**payload, "detections": []}) + "\n")
                summary["missing_images"] += 1
                continue

            detections = detector.run(image)
            base_payload = image_payload(record, image=image)
            bbox_detections = []
            keypoint_detections = []
            for detection_index, detection in enumerate(detections):
                detection_id = f"{record['sample_data_token']}#{detection_index}"
                stage1_bbox = rounded_box(detection.stage1_detection[:4])
                stage1_score = round(float(detection.stage1_detection[4]), 6)
                bbox_detections.append(
                    {
                        "detection_id": detection_id,
                        "bbox_xyxy": stage1_bbox,
                        "bbox_xywh": rounded_box(xyxy_to_xywh(stage1_bbox)),
                        "score": stage1_score,
                        "source": "detector",
                    }
                )

                keypoints_xy, keypoints_named = keypoints_from_detection(detection.stage2_detection)
                stage2_bbox = rounded_box(detection.stage2_detection[:4]) if detection.stage2_detection is not None else None
                keypoint_detections.append(
                    {
                        "detection_id": detection_id,
                        "bbox_xyxy": stage1_bbox,
                        "bbox_xywh": rounded_box(xyxy_to_xywh(stage1_bbox)),
                        "bbox_score": stage1_score,
                        "crop_bbox_xyxy": [int(v) for v in detection.crop_bbox_xyxy.tolist()],
                        "has_keypoints": detection.stage2_detection is not None,
                        "keypoint_score": round(float(detection.stage2_detection[4]), 6) if detection.stage2_detection is not None else None,
                        "stage2_bbox_xyxy": stage2_bbox,
                        "stage2_bbox_xywh": rounded_box(xyxy_to_xywh(stage2_bbox)) if stage2_bbox is not None else None,
                        "keypoints_xy": keypoints_xy,
                        "keypoints": keypoints_named,
                    }
                )

            bbox_handle.write(json.dumps({**base_payload, "detections": bbox_detections}) + "\n")
            keypoint_handle.write(json.dumps({**base_payload, "detections": keypoint_detections}) + "\n")

            summary["processed_images"] += 1
            summary["total_bbox_detections"] += len(bbox_detections)
            summary["total_keypoint_detections"] += sum(1 for det in keypoint_detections if det["has_keypoints"])
            if bbox_detections:
                summary["images_with_bbox"] += 1
            if any(det["has_keypoints"] for det in keypoint_detections):
                summary["images_with_keypoints"] += 1

            if args.progress_interval > 0 and index % args.progress_interval == 0:
                print(
                    "processed {}/{} images, bbox detections {}, keypoint detections {}".format(
                        index,
                        len(image_records),
                        summary["total_bbox_detections"],
                        summary["total_keypoint_detections"],
                    ),
                    flush=True,
                )

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
