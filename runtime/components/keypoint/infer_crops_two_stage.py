from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from handoff_common import (
    DEFAULT_WEIGHTS_DIR,
    REPO_ROOT,
    draw_detections,
    ensure_dir,
    iter_images,
    load_image_list,
    resolve_path,
)
from two_stage_keypoint import (
    TwoStageCarPoseDetector,
    detections_to_final_array,
    serialize_two_stage_detections,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run 2-stage car inference on full-frame images. "
            "Stage 1 predicts keypoint-enclosing boxes with ctdet; stage 2 predicts car keypoints inside each box crop."
        )
    )
    parser.add_argument("--image-root", type=Path, required=True, help="Root directory of full-frame images.")
    parser.add_argument("--image-list", type=Path, default=None, help="Optional text file of relative image paths under --image-root.")
    parser.add_argument(
        "--bbox-checkpoint",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR / "model_best.pth",
        help="Checkpoint used for stage-1 bbox detection.",
    )
    parser.add_argument(
        "--keypoint-checkpoint",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR / "model_best.pth",
        help="Checkpoint used for stage-2 crop keypoint detection.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "inference_two_stage",
        help="Directory for predictions.jsonl, summary.json, and optional visualizations.",
    )
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=-1)
    parser.add_argument("--gpus", default="0", help="CUDA device string. Use -1 for CPU.")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument(
        "--crop-margin",
        type=float,
        default=0.0,
        help="Extra context added around the stage-1 predicted bbox before stage-2 inference.",
    )
    parser.add_argument("--stage1-score-thresh", type=float, default=0.1)
    parser.add_argument("--stage2-score-thresh", type=float, default=0.1)
    parser.add_argument("--max-detections", type=int, default=50)
    parser.add_argument(
        "--final-bbox-source",
        choices=["stage1", "stage2"],
        default="stage1",
        help="Whether the exported bbox comes from stage 1 or the remapped stage-2 detection.",
    )
    parser.add_argument("--save-viz", action="store_true", help="Save overlay images next to the prediction dump.")
    parser.add_argument("--viz-dir", type=Path, default=None, help="Override visualization output directory.")
    parser.add_argument("--non-recursive", action="store_true", help="Only inspect files directly under --image-root when --image-list is absent.")
    return parser.parse_args()


def resolve_image_paths(image_root: Path, image_list: Path | None, recursive: bool) -> list[Path]:
    if image_list is None:
        return list(iter_images(image_root, recursive=recursive))
    relative_paths = load_image_list(image_list)
    paths = [image_root / rel_path for rel_path in relative_paths]
    return [path for path in paths if path.exists()]


def main():
    args = parse_args()
    image_root = resolve_path(args.image_root)
    output_dir = ensure_dir(args.output_dir)
    bbox_checkpoint = resolve_path(args.bbox_checkpoint)
    keypoint_checkpoint = resolve_path(args.keypoint_checkpoint)
    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")
    if not bbox_checkpoint.exists():
        raise FileNotFoundError(f"Stage-1 checkpoint does not exist: {bbox_checkpoint}")
    if not keypoint_checkpoint.exists():
        raise FileNotFoundError(f"Stage-2 checkpoint does not exist: {keypoint_checkpoint}")

    image_list = resolve_path(args.image_list) if args.image_list else None
    if image_list is not None and not image_list.exists():
        raise FileNotFoundError(f"Image list does not exist: {image_list}")
    viz_dir = ensure_dir(args.viz_dir) if args.viz_dir else output_dir / "visualizations"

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
        final_bbox_source=args.final_bbox_source,
    )

    image_paths = resolve_image_paths(image_root=image_root, image_list=image_list, recursive=not args.non_recursive)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    predictions_path = output_dir / "predictions.jsonl"
    records = []
    total_detections = 0
    num_with_predictions = 0

    with predictions_path.open("w", encoding="utf-8") as handle:
        for image_path in image_paths:
            relative_path = str(image_path.relative_to(image_root)).replace("\\", "/")
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            detections = detector.run(image)
            final_array = detections_to_final_array(detections)
            serialized = serialize_two_stage_detections(detections)
            record = {
                "relative_path": relative_path,
                "image_size": {"height": int(image.shape[0]), "width": int(image.shape[1])},
                "num_detections": int(len(detections)),
                "best_score": float(final_array[:, 4].max()) if len(final_array) else 0.0,
                "detections": serialized,
            }
            handle.write(json.dumps(record) + "\n")
            records.append(record)
            if len(detections):
                num_with_predictions += 1
                total_detections += int(len(detections))
            if args.save_viz:
                out_path = viz_dir / relative_path
                out_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_path), draw_detections(image, final_array, score_thresh=0.0))

    summary = {
        "pipeline": "ctdet_then_multi_pose",
        "image_root": str(image_root),
        "image_list": str(image_list) if image_list else None,
        "bbox_checkpoint": str(bbox_checkpoint),
        "keypoint_checkpoint": str(keypoint_checkpoint),
        "num_images": len(records),
        "num_with_predictions": num_with_predictions,
        "total_detections": total_detections,
        "topk": args.topk,
        "max_detections": args.max_detections,
        "crop_margin": args.crop_margin,
        "stage1_score_thresh": args.stage1_score_thresh,
        "stage2_score_thresh": args.stage2_score_thresh,
        "final_bbox_source": args.final_bbox_source,
        "predictions_path": str(predictions_path),
        "visualization_dir": str(viz_dir) if args.save_viz else None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
