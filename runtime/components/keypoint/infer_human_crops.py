from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from handoff_common import ensure_dir, iter_images, load_image_list, resolve_path


REPO_ROOT = Path(__file__).resolve().parent
DET2D_SRC = REPO_ROOT / "2ddet" / "src"
DEFAULT_HUMAN_CHECKPOINT = REPO_ROOT / "weights" / "coco_hp" / "multi_pose_dla_3x.pth"

COCO_HUMAN_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

COCO_HUMAN_EDGES = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

JOINT_COLORS = [
    (255, 0, 255),
    (255, 0, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 0, 255),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 2ddet COCO human pose inference on cropped person images.")
    parser.add_argument("--image-root", type=Path, required=True, help="Root directory of cropped person images.")
    parser.add_argument("--image-list", type=Path, default=None, help="Optional text file of relative image paths.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HUMAN_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "human_inference")
    parser.add_argument("--viz-dir", type=Path, default=None)
    parser.add_argument("--score-thresh", type=float, default=0.05)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=-1)
    parser.add_argument("--gpus", default="0", help="CUDA device string. Use -1 for CPU.")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--non-recursive", action="store_true")
    return parser.parse_args()


def setup_detector(checkpoint: Path, topk: int, gpus: str, arch: str):
    if str(DET2D_SRC) not in sys.path:
        sys.path.insert(0, str(DET2D_SRC))
    import _init_paths  # noqa: F401
    from detectors.detector_factory import detector_factory
    from opts import opts

    opt = opts().init(
        [
            "multi_pose",
            "--dataset",
            "coco_hp",
            "--arch",
            arch,
            "--load_model",
            str(checkpoint),
            "--gpus",
            gpus,
            "--keep_res",
            "--K",
            str(topk),
            "--nms",
        ]
    )
    opt.debug = 0
    return detector_factory[opt.task](opt)


def resolve_image_paths(image_root: Path, image_list: Path | None, recursive: bool) -> list[Path]:
    if image_list is None:
        return list(iter_images(image_root, recursive=recursive))
    relative_paths = load_image_list(image_list)
    return [image_root / rel_path for rel_path in relative_paths if (image_root / rel_path).exists()]


def select_top_detection(detections: np.ndarray) -> np.ndarray:
    if detections.size == 0:
        return np.zeros((0, 39), dtype=np.float32)
    best_idx = int(np.argmax(detections[:, 4]))
    return detections[best_idx : best_idx + 1]


def draw_human_pose(image: np.ndarray, detections: np.ndarray, score_thresh: float) -> np.ndarray:
    canvas = image.copy()
    for det in detections:
        if float(det[4]) < score_thresh:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in det[:4]]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (40, 220, 255), 2)
        cv2.putText(
            canvas,
            f"{float(det[4]):.2f}",
            (x0, max(y0 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 220, 255),
            1,
            cv2.LINE_AA,
        )
        points = det[5:39].reshape(17, 2)
        for edge in COCO_HUMAN_EDGES:
            p0 = points[edge[0]]
            p1 = points[edge[1]]
            if min(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])) <= 0.0:
                continue
            cv2.line(
                canvas,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )
        for idx, (px, py) in enumerate(points):
            if float(px) <= 0.0 and float(py) <= 0.0:
                continue
            cv2.circle(canvas, (int(round(px)), int(round(py))), 3, JOINT_COLORS[idx], -1)
    return canvas


def serialize_detections(detections: np.ndarray) -> list[dict]:
    payload = []
    for det in detections:
        payload.append(
            {
                "bbox_xyxy": [round(float(v), 2) for v in det[:4]],
                "score": round(float(det[4]), 6),
                "keypoints_xy": [
                    {
                        "name": COCO_HUMAN_KEYPOINT_NAMES[idx],
                        "xy": [round(float(x), 2), round(float(y), 2)],
                    }
                    for idx, (x, y) in enumerate(det[5:39].reshape(17, 2))
                ],
            }
        )
    return payload


def main() -> None:
    args = parse_args()
    image_root = resolve_path(args.image_root)
    checkpoint = resolve_path(args.checkpoint)
    output_dir = ensure_dir(args.output_dir)
    viz_dir = ensure_dir(args.viz_dir) if args.viz_dir else ensure_dir(output_dir / "visualizations")
    image_list = resolve_path(args.image_list) if args.image_list else None

    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if image_list is not None and not image_list.exists():
        raise FileNotFoundError(f"Image list does not exist: {image_list}")

    detector = setup_detector(checkpoint=checkpoint, topk=args.topk, gpus=args.gpus, arch=args.arch)
    image_paths = resolve_image_paths(image_root=image_root, image_list=image_list, recursive=not args.non_recursive)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    records = []
    num_with_predictions = 0
    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for image_path in image_paths:
            relative_path = str(image_path.relative_to(image_root)).replace("\\", "/")
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            ret = detector.run(str(image_path))
            raw_detections = np.asarray(ret["results"].get(1, []), dtype=np.float32).reshape(-1, 39)
            kept = select_top_detection(raw_detections)
            if len(kept):
                num_with_predictions += 1
            record = {
                "relative_path": relative_path,
                "image_size": {"height": int(image.shape[0]), "width": int(image.shape[1])},
                "num_detections": int(len(kept)),
                "best_score": float(kept[:, 4].max()) if len(kept) else 0.0,
                "detections": serialize_detections(kept),
            }
            handle.write(json.dumps(record) + "\n")
            records.append(record)

            out_path = viz_dir / relative_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            rendered = draw_human_pose(image, kept, score_thresh=args.score_thresh)
            cv2.imwrite(str(out_path), rendered)

    summary = {
        "checkpoint": str(checkpoint),
        "image_root": str(image_root),
        "image_list": str(image_list) if image_list else None,
        "num_images": len(records),
        "num_with_predictions": num_with_predictions,
        "predictions_path": str(predictions_path),
        "visualization_dir": str(viz_dir),
        "score_thresh": args.score_thresh,
        "selection_mode": "top1_per_image",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
