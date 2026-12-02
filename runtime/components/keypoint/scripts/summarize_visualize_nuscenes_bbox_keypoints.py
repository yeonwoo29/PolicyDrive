from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from handoff_common import GROUP_COLORS, KEYPOINT_GROUPS, KEYPOINT_NAMES  # noqa: E402


DEFAULT_RESULT_DIR = REPO_ROOT / "outputs" / "nuscenes_bbox_keypoint_inference_full_20260511"
DEFAULT_MANIFEST = Path("/data/nuscene/exports/vehicle_crops_trainval_6view_manifest.jsonl")

SKELETON_EDGES = [
    (0, 2),
    (1, 3),
    (0, 1),
    (2, 3),
    (4, 6),
    (5, 7),
    (4, 5),
    (6, 7),
    (8, 10),
    (9, 11),
    (8, 9),
    (10, 11),
    (0, 8),
    (1, 9),
    (2, 10),
    (3, 11),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize nuScenes bbox/keypoint JSONL outputs and render overlay visualizations."
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--bbox-jsonl", type=Path, default=None)
    parser.add_argument("--keypoint-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--category", default="car")
    parser.add_argument("--gt-bbox-field", default="label_bbox_xyxy", choices=["label_bbox_xyxy", "bbox_xyxy"])
    parser.add_argument("--num-bbox-images", type=int, default=1000)
    parser.add_argument("--num-keypoint-images", type=int, default=1000)
    parser.add_argument("--vis-bbox-score-thresh", type=float, default=0.05)
    parser.add_argument("--vis-keypoint-score-thresh", type=float, default=0.05)
    parser.add_argument(
        "--vis-keypoint-bbox-score-thresh",
        type=float,
        default=0.0,
        help="Only render keypoint detections whose stage-1 bbox score is at least this value.",
    )
    parser.add_argument("--max-vis-detections", type=int, default=30)
    parser.add_argument("--pr-score-thresholds", default="0.05,0.1,0.2,0.3,0.5")
    parser.add_argument("--pr-iou-thresholds", default="0.5,0.75")
    parser.add_argument("--progress-interval", type=int, default=10000)
    return parser.parse_args()


def resolve(path: Path | str) -> Path:
    return Path(path).expanduser().resolve()


def ensure_dir(path: Path | str) -> Path:
    directory = resolve(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + max(0.0, w), y + max(0.0, h)]


def bbox_iou(a: list[float] | tuple[float, float, float, float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def summarize_values(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "p50": float(np.percentile(array, 50)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
    }


def load_gt(manifest_path: Path, category: str, gt_bbox_field: str) -> tuple[dict[str, list[list[float]]], dict]:
    gt_by_token: dict[str, list[list[float]]] = defaultdict(list)
    image_info: dict[str, dict] = {}
    category_counts: dict[str, int] = defaultdict(int)
    selected_rows = 0
    skipped_invalid = 0

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            category_name = str(row.get("category_name", ""))
            category_counts[category_name] += 1
            if category != "all" and category_name != category:
                continue
            token = row.get("sample_data_token")
            if not token:
                continue
            selected_rows += 1
            bbox = row.get(gt_bbox_field)
            if bbox is None and gt_bbox_field == "label_bbox_xyxy":
                bbox = row.get("bbox_xyxy")
            if bbox is None and gt_bbox_field == "bbox_xyxy":
                bbox = row.get("label_bbox_xyxy")
            if bbox is None and row.get("label_bbox_xywh") is not None:
                bbox = xywh_to_xyxy(row["label_bbox_xywh"])
            if bbox is None:
                skipped_invalid += 1
                continue
            bbox = [float(v) for v in bbox]
            if len(bbox) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                skipped_invalid += 1
                continue
            gt_by_token[str(token)].append(bbox)
            if token not in image_info:
                image_info[str(token)] = {
                    "source_image_path": row.get("source_image_path"),
                    "source_file_name": row.get("source_file_name"),
                    "camera_name": row.get("camera_name"),
                    "sample_token": row.get("sample_token"),
                    "image_size": row.get("image_size"),
                }

    summary = {
        "manifest": str(manifest_path),
        "category": category,
        "gt_bbox_field": gt_bbox_field,
        "category_counts": dict(category_counts),
        "selected_rows": selected_rows,
        "gt_images": len(gt_by_token),
        "gt_boxes": sum(len(v) for v in gt_by_token.values()),
        "skipped_invalid_gt": skipped_invalid,
    }
    return dict(gt_by_token), summary


def score_sorted_pr(
    detections: list[tuple[float, str, tuple[float, float, float, float]]],
    gt_by_token: dict[str, list[list[float]]],
    iou_threshold: float,
    score_thresholds: list[float],
) -> dict[str, dict]:
    thresholds = sorted(score_thresholds, reverse=True)
    total_gt = sum(len(items) for items in gt_by_token.values())
    matched = {token: bytearray(len(items)) for token, items in gt_by_token.items()}
    results: dict[str, dict] = {}
    next_threshold_index = 0
    tp = 0
    fp = 0

    def snapshot(threshold: float) -> None:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / total_gt if total_gt > 0 else 0.0
        results[f"{threshold:.2f}"] = {
            "score_threshold": threshold,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(max(total_gt - tp, 0)),
            "precision": float(precision),
            "recall": float(recall),
        }

    for score, token, bbox in detections:
        while next_threshold_index < len(thresholds) and score < thresholds[next_threshold_index]:
            snapshot(thresholds[next_threshold_index])
            next_threshold_index += 1
        if next_threshold_index >= len(thresholds):
            break

        gt_boxes = gt_by_token.get(token)
        if not gt_boxes:
            fp += 1
            continue

        best_iou = 0.0
        best_gt_index = -1
        used = matched[token]
        for gt_index, gt_bbox in enumerate(gt_boxes):
            if used[gt_index]:
                continue
            iou = bbox_iou(bbox, gt_bbox)
            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index
        if best_gt_index >= 0 and best_iou >= iou_threshold:
            used[best_gt_index] = 1
            tp += 1
        else:
            fp += 1

    while next_threshold_index < len(thresholds):
        snapshot(thresholds[next_threshold_index])
        next_threshold_index += 1
    return results


def draw_label(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    x, y = origin
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_box(
    image: np.ndarray,
    box: list[float] | tuple[float, float, float, float],
    color: tuple[int, int, int],
    label: str | None = None,
    thickness: int = 2,
) -> None:
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    cv2.rectangle(image, (x0, y0), (x1, y1), color, thickness)
    if label:
        draw_label(image, label, (x0, max(y0 - 6, 14)), color)


def draw_bbox_visualization(
    record: dict,
    gt_boxes: list[list[float]],
    output_path: Path,
    score_thresh: float,
    max_detections: int,
) -> bool:
    image_path = record.get("source_image_path")
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    canvas = image.copy()
    for gt_index, gt_box in enumerate(gt_boxes):
        draw_box(canvas, gt_box, (50, 220, 50), f"GT {gt_index}", thickness=2)
    drawn = 0
    detections = sorted(record.get("detections", []), key=lambda item: float(item.get("score", 0.0)), reverse=True)
    for det in detections:
        score = float(det.get("score", 0.0))
        if score < score_thresh:
            continue
        draw_box(canvas, det["bbox_xyxy"], (255, 180, 0), f"bbox {score:.2f}", thickness=2)
        drawn += 1
        if drawn >= max_detections:
            break
    if drawn == 0:
        return False
    draw_label(canvas, f"GT green | detector cyan | drawn={drawn}", (12, 24), (255, 255, 255))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(output_path), canvas))


def keypoint_color(index: int) -> tuple[int, int, int]:
    group = KEYPOINT_GROUPS[index] if index < len(KEYPOINT_GROUPS) else "roof"
    return GROUP_COLORS.get(group, (255, 255, 255))


def draw_keypoints(
    image: np.ndarray,
    points: list[list[float]],
    radius: int = 3,
) -> None:
    for left, right in SKELETON_EDGES:
        if left >= len(points) or right >= len(points):
            continue
        p0 = points[left]
        p1 = points[right]
        if not p0 or not p1:
            continue
        x0, y0 = [int(round(v)) for v in p0]
        x1, y1 = [int(round(v)) for v in p1]
        cv2.line(image, (x0, y0), (x1, y1), (230, 230, 230), 1, cv2.LINE_AA)
    for index, point in enumerate(points):
        if not point:
            continue
        x, y = [int(round(v)) for v in point]
        color = keypoint_color(index)
        cv2.circle(image, (x, y), radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), radius, color, -1, cv2.LINE_AA)


def draw_keypoint_visualization(
    record: dict,
    output_path: Path,
    keypoint_score_thresh: float,
    bbox_score_thresh: float,
    max_detections: int,
) -> bool:
    image_path = record.get("source_image_path")
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    canvas = image.copy()
    detections = [
        det
        for det in record.get("detections", [])
        if det.get("has_keypoints") and det.get("keypoints_xy") is not None
    ]
    detections.sort(key=lambda item: float(item.get("keypoint_score") or 0.0), reverse=True)
    drawn = 0
    for det in detections:
        keypoint_score = float(det.get("keypoint_score") or 0.0)
        bbox_score = float(det.get("bbox_score") or 0.0)
        if keypoint_score < keypoint_score_thresh:
            continue
        if bbox_score < bbox_score_thresh:
            continue
        draw_box(canvas, det["bbox_xyxy"], (255, 180, 0), f"bbox {bbox_score:.2f}", 1)
        crop_box = det.get("crop_bbox_xyxy")
        if crop_box:
            draw_box(canvas, crop_box, (160, 160, 160), None, 1)
        stage2_box = det.get("stage2_bbox_xyxy")
        if stage2_box:
            draw_box(canvas, stage2_box, (0, 180, 255), f"kp {keypoint_score:.2f}", 2)
        draw_keypoints(canvas, det["keypoints_xy"])
        drawn += 1
        if drawn >= max_detections:
            break
    if drawn == 0:
        return False
    draw_label(canvas, f"bbox cyan | crop gray | stage2 orange | keypoints drawn={drawn}", (12, 24), (255, 255, 255))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(output_path), canvas))


def output_image_name(index: int, record: dict) -> str:
    camera = str(record.get("camera_name") or "camera")
    token = str(record.get("sample_data_token") or index)
    return f"{index:06d}_{camera}_{token}.jpg"


def process_bbox_jsonl(
    bbox_jsonl: Path,
    gt_by_token: dict[str, list[list[float]]],
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[tuple[float, str, tuple[float, float, float, float]]], dict]:
    vis_dir = ensure_dir(output_dir / "bbox_1000")
    detections_for_pr: list[tuple[float, str, tuple[float, float, float, float]]] = []
    score_values: list[float] = []
    detections_per_image: list[int] = []
    rendered = 0
    skipped_render = 0
    lines = 0
    images_with_detections = 0

    with bbox_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            lines += 1
            record = json.loads(line)
            token = str(record.get("sample_data_token"))
            detections = record.get("detections", [])
            detections_per_image.append(len(detections))
            if detections:
                images_with_detections += 1
            for det in detections:
                score = float(det.get("score", 0.0))
                box = tuple(float(v) for v in det["bbox_xyxy"])
                score_values.append(score)
                detections_for_pr.append((score, token, box))

            if rendered < args.num_bbox_images and detections:
                output_path = vis_dir / output_image_name(rendered + 1, record)
                if draw_bbox_visualization(
                    record=record,
                    gt_boxes=gt_by_token.get(token, []),
                    output_path=output_path,
                    score_thresh=args.vis_bbox_score_thresh,
                    max_detections=args.max_vis_detections,
                ):
                    rendered += 1
                else:
                    skipped_render += 1

            if args.progress_interval > 0 and lines % args.progress_interval == 0:
                print(f"[bbox] processed {lines} records, rendered {rendered}", flush=True)

    detections_for_pr.sort(key=lambda item: item[0], reverse=True)
    summary = {
        "bbox_jsonl": str(bbox_jsonl),
        "records": lines,
        "images_with_detections": images_with_detections,
        "total_detections": len(detections_for_pr),
        "detections_per_image": summarize_values([float(v) for v in detections_per_image]),
        "score": summarize_values(score_values),
        "visualization_dir": str(vis_dir),
        "rendered_visualizations": rendered,
        "skipped_visualizations": skipped_render,
        "vis_score_threshold": args.vis_bbox_score_thresh,
        "max_vis_detections": args.max_vis_detections,
    }
    return detections_for_pr, summary


def process_keypoint_jsonl(keypoint_jsonl: Path, output_dir: Path, args: argparse.Namespace) -> dict:
    vis_dir = ensure_dir(output_dir / "keypoint_1000")
    keypoint_scores: list[float] = []
    bbox_scores_with_keypoints: list[float] = []
    detections_per_image: list[int] = []
    keypoint_detections_per_image: list[int] = []
    rendered = 0
    skipped_render = 0
    lines = 0
    images_with_any_detection = 0
    images_with_keypoints = 0
    total_detections = 0
    total_keypoint_detections = 0
    total_keypoint_detections_over_vis_bbox_threshold = 0
    keypoints_outside_image = 0
    total_points = 0

    with keypoint_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            lines += 1
            record = json.loads(line)
            detections = record.get("detections", [])
            detections_per_image.append(len(detections))
            if detections:
                images_with_any_detection += 1
            keypoint_count = 0
            width = int(record.get("image_size", {}).get("width") or 0)
            height = int(record.get("image_size", {}).get("height") or 0)
            for det in detections:
                total_detections += 1
                if not det.get("has_keypoints"):
                    continue
                if float(det.get("bbox_score") or 0.0) >= args.vis_keypoint_bbox_score_thresh:
                    total_keypoint_detections_over_vis_bbox_threshold += 1
                keypoint_count += 1
                total_keypoint_detections += 1
                keypoint_scores.append(float(det.get("keypoint_score") or 0.0))
                bbox_scores_with_keypoints.append(float(det.get("bbox_score") or 0.0))
                for point in det.get("keypoints_xy") or []:
                    if not point:
                        continue
                    total_points += 1
                    x, y = float(point[0]), float(point[1])
                    if x < 0 or y < 0 or (width > 0 and x >= width) or (height > 0 and y >= height):
                        keypoints_outside_image += 1
            keypoint_detections_per_image.append(keypoint_count)
            if keypoint_count > 0:
                images_with_keypoints += 1
            if rendered < args.num_keypoint_images and keypoint_count > 0:
                output_path = vis_dir / output_image_name(rendered + 1, record)
                if draw_keypoint_visualization(
                    record=record,
                    output_path=output_path,
                    keypoint_score_thresh=args.vis_keypoint_score_thresh,
                    bbox_score_thresh=args.vis_keypoint_bbox_score_thresh,
                    max_detections=args.max_vis_detections,
                ):
                    rendered += 1
                else:
                    skipped_render += 1

            if args.progress_interval > 0 and lines % args.progress_interval == 0:
                print(f"[keypoint] processed {lines} records, rendered {rendered}", flush=True)

    return {
        "keypoint_jsonl": str(keypoint_jsonl),
        "records": lines,
        "images_with_any_detection": images_with_any_detection,
        "images_with_keypoints": images_with_keypoints,
        "total_detections": total_detections,
        "total_keypoint_detections": total_keypoint_detections,
        "total_keypoint_detections_over_vis_bbox_threshold": total_keypoint_detections_over_vis_bbox_threshold,
        "keypoint_detection_rate_over_bbox_detections": (
            total_keypoint_detections / total_detections if total_detections else 0.0
        ),
        "image_keypoint_rate": images_with_keypoints / lines if lines else 0.0,
        "detections_per_image": summarize_values([float(v) for v in detections_per_image]),
        "keypoint_detections_per_image": summarize_values([float(v) for v in keypoint_detections_per_image]),
        "keypoint_score": summarize_values(keypoint_scores),
        "bbox_score_for_keypoint_detections": summarize_values(bbox_scores_with_keypoints),
        "total_points": total_points,
        "keypoints_outside_image": keypoints_outside_image,
        "visualization_dir": str(vis_dir),
        "rendered_visualizations": rendered,
        "skipped_visualizations": skipped_render,
        "vis_keypoint_score_threshold": args.vis_keypoint_score_thresh,
        "vis_keypoint_bbox_score_threshold": args.vis_keypoint_bbox_score_thresh,
        "max_vis_detections": args.max_vis_detections,
    }


def main() -> None:
    args = parse_args()
    result_dir = resolve(args.result_dir)
    manifest_path = resolve(args.manifest)
    bbox_jsonl = resolve(args.bbox_jsonl or result_dir / "nuscenes_bbox_predictions.jsonl")
    keypoint_jsonl = resolve(args.keypoint_jsonl or result_dir / "nuscenes_bbox_keypoint_predictions.jsonl")
    output_dir = ensure_dir(args.output_dir or result_dir / "summary_visualizations")

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not bbox_jsonl.exists():
        raise FileNotFoundError(f"Bbox JSONL not found: {bbox_jsonl}")
    if not keypoint_jsonl.exists():
        raise FileNotFoundError(f"Keypoint JSONL not found: {keypoint_jsonl}")

    gt_by_token, gt_summary = load_gt(manifest_path, args.category, args.gt_bbox_field)
    print(f"[gt] loaded {gt_summary['gt_boxes']} boxes from {gt_summary['gt_images']} images", flush=True)

    detections_for_pr, bbox_summary = process_bbox_jsonl(bbox_jsonl, gt_by_token, output_dir, args)
    print(f"[bbox] collected {len(detections_for_pr)} detections", flush=True)

    score_thresholds = parse_float_list(args.pr_score_thresholds)
    iou_thresholds = parse_float_list(args.pr_iou_thresholds)
    pr_results = {}
    for iou_threshold in iou_thresholds:
        print(f"[bbox] calculating precision/recall @ IoU {iou_threshold:.2f}", flush=True)
        pr_results[f"iou_{iou_threshold:.2f}"] = score_sorted_pr(
            detections=detections_for_pr,
            gt_by_token=gt_by_token,
            iou_threshold=iou_threshold,
            score_thresholds=score_thresholds,
        )

    keypoint_summary = process_keypoint_jsonl(keypoint_jsonl, output_dir, args)

    summary = {
        "gt": gt_summary,
        "bbox": bbox_summary,
        "bbox_precision_recall": pr_results,
        "keypoint": keypoint_summary,
        "notes": [
            "bbox precision/recall uses nuScenes manifest GT boxes and greedy score-sorted matching.",
            "keypoint accuracy cannot be computed on nuScenes because this manifest has no keypoint GT labels.",
        ],
    }
    summary_path = output_dir / "summary_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
