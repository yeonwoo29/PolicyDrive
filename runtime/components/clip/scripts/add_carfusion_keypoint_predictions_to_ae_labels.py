#!/usr/bin/env python3
"""Add 2ddet multi_pose predictions to CarFusion AE label JSONL."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
KEYPOINT_REPO = Path(r"C:\workspace\keypoint")
if str(KEYPOINT_REPO) not in sys.path:
    sys.path.insert(0, str(KEYPOINT_REPO))

from handoff_common import detections_to_array, make_detector, select_top_detection, serialize_detections  # noqa: E402
from infer_crops import run_detector_with_safe_k  # noqa: E402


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\carfusion_detector_crop_occlusion_ae_labels\pairs_occlusion_labels.jsonl"),
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path(r"C:\workspace\clip\outputs\carfusion_detector_crop_occlusion_ae_labels\pairs_with_keypoint_predictions.jsonl"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(r"C:\workspace\keypoint\outputs\carfusion_nusc_bbox_to_kp_full_continue_20260509_multi_pose\model_best.pth"),
    )
    parser.add_argument("--keypoint-repo", type=Path, default=KEYPOINT_REPO)
    parser.add_argument("--dataset", default="carfusion_kpbox_crop_hp")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def to_local_path(path_value: str | Path) -> Path:
    raw = str(path_value)
    if raw.startswith("/mnt/"):
        parts = PurePosixPath(raw).parts
        if len(parts) > 3:
            return Path(parts[2].upper() + ":\\", *parts[3:])
    return Path(raw)


def read_jsonl(path: Path, limit: int = 0) -> Iterable[Dict[str, Any]]:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
            count += 1
            if limit > 0 and count >= limit:
                break


def load_existing_record_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    record_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("record_id"):
                record_ids.add(str(row["record_id"]))
    return record_ids


def keypoints_to_named_dict(det: np.ndarray) -> Dict[str, List[float]]:
    points = det[5:].reshape(-1, 2)
    reordered = points[REORDER_TO_AUTOENCODER]
    return {
        name: [round(float(point[0]), 4), round(float(point[1]), 4)]
        for name, point in zip(AUTOENCODER_KEYPOINT_NAMES, reordered)
    }


def main() -> None:
    args = parse_args()
    keypoint_repo = to_local_path(args.keypoint_repo)
    if str(keypoint_repo) not in sys.path:
        sys.path.insert(0, str(keypoint_repo))

    input_jsonl = to_local_path(args.input_jsonl)
    output_jsonl = to_local_path(args.output_jsonl)
    checkpoint = to_local_path(args.checkpoint)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if not input_jsonl.exists():
        raise FileNotFoundError(f"Missing input JSONL: {input_jsonl}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing keypoint checkpoint: {checkpoint}")

    existing_ids = load_existing_record_ids(output_jsonl) if args.resume else set()
    mode = "a" if args.resume and output_jsonl.exists() else "w"

    detector = make_detector(
        checkpoint=checkpoint,
        topk=args.topk,
        gpus=args.gpus,
        dataset=args.dataset,
        arch=args.arch,
        task="multi_pose",
    )

    started = time.time()
    processed = 0
    written = 0
    missing_images = 0
    missing_predictions = 0
    skipped_existing = 0

    with output_jsonl.open(mode, encoding="utf-8") as out:
        for record in read_jsonl(input_jsonl, limit=args.max_records):
            record_id = str(record.get("record_id", ""))
            if record_id in existing_ids:
                skipped_existing += 1
                continue

            processed += 1
            image_path = to_local_path(record["image_path"])
            if not image_path.exists():
                missing_images += 1
                continue

            try:
                _, ret = run_detector_with_safe_k(detector, image_path)
            except Exception as exc:  # keep long jobs resumable
                updated = dict(record)
                updated["prediction_error"] = f"{type(exc).__name__}: {exc}"
                out.write(json.dumps(updated, ensure_ascii=False) + "\n")
                written += 1
                continue

            detections = detections_to_array(ret["results"].get(1, []))
            kept = select_top_detection(detections)
            updated = dict(record)
            if len(kept) == 0:
                missing_predictions += 1
            else:
                det = kept[0]
                updated["pred_keypoints"] = keypoints_to_named_dict(det)
                updated["keypoint_detection_score"] = round(float(det[4]), 6)
                updated["keypoint_pred_bbox_xyxy"] = [round(float(v), 4) for v in det[:4]]
                updated["raw_keypoint_detection"] = serialize_detections(kept)[0]

            out.write(json.dumps(updated, ensure_ascii=False) + "\n")
            written += 1

            if args.progress_every > 0 and processed % args.progress_every == 0:
                elapsed = max(time.time() - started, 1e-6)
                rate = processed / elapsed
                print(
                    f"processed={processed} written={written} "
                    f"missing_images={missing_images} missing_predictions={missing_predictions} "
                    f"rate={rate:.2f}/s output={output_jsonl}",
                    flush=True,
                )

    summary = {
        "input_jsonl": str(input_jsonl),
        "output_jsonl": str(output_jsonl),
        "checkpoint": str(checkpoint),
        "dataset": args.dataset,
        "processed": processed,
        "written": written,
        "skipped_existing": skipped_existing,
        "missing_images": missing_images,
        "missing_predictions": missing_predictions,
        "elapsed_sec": round(time.time() - started, 3),
    }
    summary_path = output_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
