from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from handoff_common import (
    DEFAULT_WEIGHTS_DIR,
    REPO_ROOT,
    ctdet_detections_to_array,
    draw_bbox_detections,
    ensure_dir,
    iter_images,
    load_image_list,
    make_ctdet_detector,
    resolve_path,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run bbox-only ctdet inference on full-frame images.")
    parser.add_argument("--image-root", type=Path, required=True, help="Root directory of full-frame images.")
    parser.add_argument("--image-list", type=Path, default=None, help="Optional text file of relative image paths under --image-root.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS_DIR / "model_best.pth", help="Checkpoint to use for inference.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "ctdet_inference", help="Directory for predictions and overlays.")
    parser.add_argument("--score-thresh", type=float, default=0.1)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=-1)
    parser.add_argument("--gpus", default="0", help="CUDA device string. Use -1 for CPU.")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--save-viz", action="store_true", help="Save bbox overlay images.")
    parser.add_argument("--viz-dir", type=Path, default=None)
    parser.add_argument("--non-recursive", action="store_true")
    return parser.parse_args()


def resolve_image_paths(image_root: Path, image_list: Path | None, recursive: bool) -> list[Path]:
    if image_list is None:
        return list(iter_images(image_root, recursive=recursive))
    relative_paths = load_image_list(image_list)
    return [image_root / rel_path for rel_path in relative_paths if (image_root / rel_path).exists()]


def main():
    args = parse_args()
    image_root = resolve_path(args.image_root)
    checkpoint = resolve_path(args.checkpoint)
    output_dir = ensure_dir(args.output_dir)
    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    image_list = resolve_path(args.image_list) if args.image_list else None
    if image_list is not None and not image_list.exists():
        raise FileNotFoundError(f"Image list does not exist: {image_list}")
    viz_dir = ensure_dir(args.viz_dir) if args.viz_dir else output_dir / "visualizations"

    detector = make_ctdet_detector(
        checkpoint=checkpoint,
        topk=args.topk,
        gpus=args.gpus,
        arch=args.arch,
    )

    image_paths = resolve_image_paths(image_root=image_root, image_list=image_list, recursive=not args.non_recursive)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    predictions_path = output_dir / "predictions.jsonl"
    num_with_predictions = 0
    total_detections = 0
    records = []

    with predictions_path.open("w", encoding="utf-8") as handle:
        for image_path in image_paths:
            relative_path = str(image_path.relative_to(image_root)).replace("\\", "/")
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            ret = detector.run(image)
            detections = ctdet_detections_to_array(ret["results"].get(1, []))
            kept = detections[detections[:, 4] >= args.score_thresh] if len(detections) else detections
            record = {
                "relative_path": relative_path,
                "image_size": {"height": int(image.shape[0]), "width": int(image.shape[1])},
                "num_detections": int(len(kept)),
                "best_score": float(kept[:, 4].max()) if len(kept) else 0.0,
                "detections": [
                    {
                        "bbox_xyxy": [round(float(v), 2) for v in det[:4]],
                        "score": round(float(det[4]), 6),
                    }
                    for det in kept
                ],
            }
            handle.write(json.dumps(record) + "\n")
            records.append(record)
            if len(kept):
                num_with_predictions += 1
                total_detections += int(len(kept))
            if args.save_viz:
                out_path = viz_dir / relative_path
                out_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_path), draw_bbox_detections(image, kept, score_thresh=args.score_thresh))

    summary = {
        "image_root": str(image_root),
        "image_list": str(image_list) if image_list else None,
        "checkpoint": str(checkpoint),
        "num_images": len(records),
        "num_with_predictions": num_with_predictions,
        "total_detections": total_detections,
        "score_thresh": args.score_thresh,
        "topk": args.topk,
        "predictions_path": str(predictions_path),
        "visualization_dir": str(viz_dir) if args.save_viz else None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
