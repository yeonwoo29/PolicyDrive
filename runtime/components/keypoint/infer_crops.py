from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from handoff_common import (
    DEFAULT_WEIGHTS_DIR,
    REPO_ROOT,
    detections_to_array,
    draw_detections,
    ensure_dir,
    iter_images,
    load_image_list,
    make_detector,
    resolve_path,
    select_top_detection,
    serialize_detections,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run keypoint inference on a folder of cropped vehicle images.")
    parser.add_argument("--image-root", type=Path, required=True, help="Root directory of cropped vehicle images.")
    parser.add_argument("--image-list", type=Path, default=None, help="Optional text file of relative image paths under --image-root.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS_DIR / "model_best.pth", help="Checkpoint to use for inference.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "inference", help="Directory for predictions.jsonl and summary.json.")
    parser.add_argument("--score-thresh", type=float, default=0.25, help="Retained for summary compatibility. Inference now always keeps the top-1 detection per image.")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=-1)
    parser.add_argument("--gpus", default="0", help="CUDA device string. Use -1 for CPU.")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--dataset", default="carfusion_crop_hp", help="2ddet dataset name for decoding.")
    parser.add_argument("--save-viz", action="store_true", help="Save overlay images next to the prediction dump.")
    parser.add_argument("--viz-dir", type=Path, default=None, help="Override visualization output directory.")
    parser.add_argument("--non-recursive", action="store_true", help="Only inspect files directly under --image-root.")
    return parser.parse_args()


def resolve_image_paths(image_root: Path, image_list: Path | None, recursive: bool) -> list[Path]:
    if image_list is None:
        return list(iter_images(image_root, recursive=recursive))
    relative_paths = load_image_list(image_list)
    return [image_root / rel_path for rel_path in relative_paths if (image_root / rel_path).exists()]


def run_detector_with_safe_k(detector, image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    original_k = int(detector.opt.K)
    images, meta = detector.pre_process(image, scale=1.0)
    safe_k = int(min(original_k, int(meta["out_height"]) * int(meta["out_width"])))
    detector.opt.K = max(1, safe_k)
    try:
        return image, detector.run(str(image_path))
    finally:
        detector.opt.K = original_k


def main():
    args = parse_args()
    image_root = resolve_path(args.image_root)
    output_dir = ensure_dir(args.output_dir)
    checkpoint = resolve_path(args.checkpoint)
    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    image_list = resolve_path(args.image_list) if args.image_list else None
    if image_list is not None and not image_list.exists():
        raise FileNotFoundError(f"Image list does not exist: {image_list}")
    viz_dir = ensure_dir(args.viz_dir) if args.viz_dir else output_dir / "visualizations"
    recursive = not args.non_recursive

    detector = make_detector(
        checkpoint=checkpoint,
        topk=args.topk,
        gpus=args.gpus,
        dataset=args.dataset,
        arch=args.arch,
    )

    image_paths = resolve_image_paths(image_root=image_root, image_list=image_list, recursive=recursive)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    predictions_path = output_dir / "predictions.jsonl"
    records = []
    num_with_predictions = 0
    total_detections = 0

    with predictions_path.open("w", encoding="utf-8") as handle:
        for image_path in image_paths:
            relative_path = str(image_path.relative_to(image_root)).replace("\\", "/")
            try:
                image, ret = run_detector_with_safe_k(detector, image_path)
            except FileNotFoundError:
                continue
            raw_detections = ret["results"].get(1, [])
            detections = detections_to_array(raw_detections)
            kept = select_top_detection(detections)
            serialized = serialize_detections(kept)
            record = {
                "relative_path": relative_path,
                "image_size": {"height": int(image.shape[0]), "width": int(image.shape[1])},
                "num_detections": int(len(kept)),
                "best_score": float(kept[:, 4].max()) if len(kept) else 0.0,
                "detections": serialized,
            }
            handle.write(json.dumps(record) + "\n")
            records.append(record)
            if len(kept):
                num_with_predictions += 1
                total_detections += int(len(kept))
            if args.save_viz:
                out_path = viz_dir / relative_path
                out_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_path), draw_detections(image, kept, score_thresh=0.0))

    summary = {
        "checkpoint": str(checkpoint),
        "image_root": str(image_root),
        "image_list": str(image_list) if image_list else None,
        "dataset": args.dataset,
        "num_images": len(records),
        "num_with_predictions": num_with_predictions,
        "total_detections": total_detections,
        "score_thresh": args.score_thresh,
        "selection_mode": "top1_per_image",
        "topk": args.topk,
        "predictions_path": str(predictions_path),
        "visualization_dir": str(viz_dir) if args.save_viz else None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
