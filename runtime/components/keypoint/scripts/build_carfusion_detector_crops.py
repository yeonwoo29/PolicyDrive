from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from handoff_common import ctdet_detections_to_array, make_ctdet_detector, resolve_path  # noqa: E402
from prepare_carfusion_two_stage import (  # noqa: E402
    build_keypoint_vector,
    compute_padded_bbox_xywh,
    crop_with_padding,
    parse_bb_labels,
    parse_gt_points,
    xywh_to_xyxy,
)


KEYPOINT_NAMES = [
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

KEYPOINT_SKELETON = [
    [1, 2],
    [1, 3],
    [2, 4],
    [3, 4],
    [5, 6],
    [5, 7],
    [6, 8],
    [7, 8],
    [9, 10],
    [9, 11],
    [10, 12],
    [11, 12],
    [1, 5],
    [2, 6],
    [3, 7],
    [4, 8],
    [5, 9],
    [6, 10],
    [7, 11],
    [8, 12],
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run a trained 2ddet ctdet detector on CarFusion full-frame images, "
            "generate expanded crops, save crop metadata JSON, and emit "
            "carfusion_kpbox_crop_hp_[train|val].json for 2ddet multi_pose."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=Path("/data/carfusion"))
    parser.add_argument("--stage1-ann-dir", type=Path, default=REPO_ROOT / "annotations" / "carfusion_kpbox")
    parser.add_argument("--output-ann-dir", type=Path, required=True)
    parser.add_argument("--crop-image-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--score-thresh", type=float, default=0.05)
    parser.add_argument("--match-iou-thresh", type=float, default=0.3)
    parser.add_argument("--expand-left", type=float, default=0.1)
    parser.add_argument("--expand-right", type=float, default=0.1)
    parser.add_argument("--expand-top", type=float, default=0.1)
    parser.add_argument("--expand-bottom", type=float, default=0.1)
    parser.add_argument("--max-train-images", type=int, default=-1)
    parser.add_argument("--max-val-images", type=int, default=-1)
    parser.add_argument("--vis-count", type=int, default=200)
    parser.add_argument("--allow-gt-fallback", action="store_true")
    parser.add_argument("--overwrite-crops", action="store_true")
    return parser.parse_args()


def ensure_dir(path: Path | str) -> Path:
    directory = resolve_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_stage2_payload() -> dict:
    return {
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "car",
                "supercategory": "vehicle",
                "keypoints": KEYPOINT_NAMES,
                "skeleton": KEYPOINT_SKELETON,
            }
        ],
    }


def xywh_to_xyxy_list(bbox_xywh: list[float]) -> list[float]:
    x0, y0, x1, y1 = xywh_to_xyxy(bbox_xywh)
    return [float(x0), float(y0), float(x1), float(y1)]


def xyxy_to_xywh_list(bbox_xyxy: list[float]) -> list[float]:
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]


def bbox_iou_xyxy(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def scene_and_stem(relative_image_path: str) -> tuple[str, str]:
    normalized = relative_image_path.replace("\\", "/")
    parts = normalized.split("/")
    if len(parts) < 3:
        raise ValueError(f"Unexpected CarFusion relative path: {relative_image_path}")
    scene = parts[0]
    stem = Path(parts[-1]).stem
    return scene, stem


def load_padding_config(stage1_ann_dir: Path) -> tuple[float, float]:
    summary_path = stage1_ann_dir / "summary.json"
    if not summary_path.exists():
        return 0.05, 16.0
    summary = load_json(summary_path)
    return float(summary.get("padding_ratio", 0.05)), float(summary.get("min_side", 16.0))


def load_raw_frame_objects(raw_root: Path, relative_image_path: str, padding_ratio: float, min_side: float) -> list[dict]:
    scene, stem = scene_and_stem(relative_image_path)
    scene_dir = raw_root / scene
    bb_path = scene_dir / "bb" / f"{stem}.txt"
    gt_path = scene_dir / "gt" / f"{stem}.txt"
    labels = parse_bb_labels(bb_path)
    gt_points = parse_gt_points(gt_path, len(labels))

    frame_objects: list[dict] = []
    for obj_idx, label in enumerate(labels):
        if label != "car":
            continue
        keypoints, visible = build_keypoint_vector(gt_points.get(obj_idx, []))
        if visible <= 0:
            continue
        bbox_xywh = compute_padded_bbox_xywh(
            keypoints=keypoints,
            padding_ratio=padding_ratio,
            min_side=min_side,
        )
        frame_objects.append(
            {
                "obj_idx": obj_idx,
                "instance_id": f"{scene}/{stem}#{obj_idx}",
                "keypoints": keypoints,
                "visible": visible,
                "gt_bbox_xywh": [float(v) for v in bbox_xywh],
                "gt_bbox_xyxy": xywh_to_xyxy_list(bbox_xywh),
            }
        )
    return frame_objects


def group_gt_entries(stage1_payload: dict) -> list[dict]:
    image_by_id = {int(image["id"]): image for image in stage1_payload.get("images", [])}
    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in stage1_payload.get("annotations", []):
        anns_by_image[int(ann["image_id"])].append(ann)
    grouped = []
    for image in stage1_payload.get("images", []):
        image_id = int(image["id"])
        anns = sorted(anns_by_image.get(image_id, []), key=lambda item: int(item["id"]))
        if not anns:
            continue
        grouped.append({"image": image, "annotations": anns})
    return grouped


def match_raw_objects_to_gt(raw_objects: list[dict], gt_anns: list[dict]) -> list[tuple[dict, dict]]:
    matches: list[tuple[dict, dict]] = []
    used_raw: set[int] = set()
    for gt_ann in gt_anns:
        gt_bbox = xywh_to_xyxy_list([float(v) for v in gt_ann["bbox"]])
        best_idx = None
        best_iou = -1.0
        for idx, raw_object in enumerate(raw_objects):
            if idx in used_raw:
                continue
            iou = bbox_iou_xyxy(gt_bbox, raw_object["gt_bbox_xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx is not None and best_iou > 0.8:
            used_raw.add(best_idx)
            matches.append((gt_ann, raw_objects[best_idx]))
    return matches


def match_predictions_to_gt(
    gt_entries: list[tuple[dict, dict]],
    predictions: list[dict],
    score_thresh: float,
    match_iou_thresh: float,
    allow_gt_fallback: bool,
) -> list[dict]:
    used_predictions: set[int] = set()
    records: list[dict] = []
    for gt_ann, raw_object in gt_entries:
        gt_bbox_xyxy = xywh_to_xyxy_list([float(v) for v in gt_ann["bbox"]])
        best_idx = None
        best_iou = -1.0
        best_score = -1.0
        for idx, prediction in enumerate(predictions):
            if idx in used_predictions:
                continue
            score = float(prediction["score"])
            if score < score_thresh:
                continue
            iou = bbox_iou_xyxy(gt_bbox_xyxy, prediction["bbox_xyxy"])
            if iou > best_iou or (math.isclose(iou, best_iou) and score > best_score):
                best_idx = idx
                best_iou = iou
                best_score = score
        if best_idx is not None and best_iou >= match_iou_thresh:
            used_predictions.add(best_idx)
            prediction = predictions[best_idx]
            records.append(
                {
                    "gt_ann": gt_ann,
                    "raw_object": raw_object,
                    "selected_bbox_xyxy": prediction["bbox_xyxy"],
                    "detector_bbox_xyxy": prediction["bbox_xyxy"],
                    "score": float(prediction["score"]),
                    "matched_iou": float(best_iou),
                    "crop_source": "detector",
                }
            )
            continue
        if allow_gt_fallback:
            records.append(
                {
                    "gt_ann": gt_ann,
                    "raw_object": raw_object,
                    "selected_bbox_xyxy": gt_bbox_xyxy,
                    "detector_bbox_xyxy": None,
                    "score": 0.0,
                    "matched_iou": float(best_iou if best_iou >= 0.0 else 0.0),
                    "crop_source": "gt_fallback",
                }
            )
    return records


def expand_bbox_xyxy(bbox_xyxy: list[float], left: float, right: float, top: float, bottom: float) -> list[float]:
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    width = max(1.0, x1 - x0)
    height = max(1.0, y1 - y0)
    return [
        x0 - width * left,
        y0 - height * top,
        x1 + width * right,
        y1 + height * bottom,
    ]


def shift_keypoints_to_crop(keypoints: list[float], crop_xyxy: tuple[int, int, int, int]) -> list[float]:
    shifted: list[float] = []
    for idx in range(0, len(keypoints), 3):
        x = float(keypoints[idx])
        y = float(keypoints[idx + 1])
        vis = int(keypoints[idx + 2])
        if vis > 0:
            shifted.extend([x - crop_xyxy[0], y - crop_xyxy[1], vis])
        else:
            shifted.extend([0.0, 0.0, 0])
    return shifted


def main():
    args = parse_args()
    raw_root = resolve_path(args.raw_root)
    stage1_ann_dir = resolve_path(args.stage1_ann_dir)
    output_ann_dir = ensure_dir(args.output_ann_dir)
    crop_image_root = ensure_dir(args.crop_image_root)
    checkpoint = resolve_path(args.checkpoint)

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw CarFusion root does not exist: {raw_root}")
    if not stage1_ann_dir.exists():
        raise FileNotFoundError(f"Stage-1 annotation dir does not exist: {stage1_ann_dir}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Detector checkpoint does not exist: {checkpoint}")

    padding_ratio, min_side = load_padding_config(stage1_ann_dir)
    detector = make_ctdet_detector(
        checkpoint=checkpoint,
        topk=args.topk,
        gpus=args.gpus,
        arch=args.arch,
    )

    stage2_payloads = {
        "train": make_stage2_payload(),
        "val": make_stage2_payload(),
    }
    manifests = {"train": [], "val": []}
    summary = {
        "raw_root": str(raw_root),
        "stage1_ann_dir": str(stage1_ann_dir),
        "output_ann_dir": str(output_ann_dir),
        "crop_image_root": str(crop_image_root),
        "checkpoint": str(checkpoint),
        "padding_ratio": padding_ratio,
        "min_side": min_side,
        "limits": {
            "max_train_images": args.max_train_images,
            "max_val_images": args.max_val_images,
        },
        "expand": {
            "left": args.expand_left,
            "right": args.expand_right,
            "top": args.expand_top,
            "bottom": args.expand_bottom,
        },
        "score_thresh": args.score_thresh,
        "match_iou_thresh": args.match_iou_thresh,
        "allow_gt_fallback": args.allow_gt_fallback,
        "splits": {},
    }

    image_id_state = {"train": 1, "val": 1}
    ann_id_state = {"train": 1, "val": 1}
    for split in ("train", "val"):
        stage1_path = stage1_ann_dir / f"carfusion_kpbox_ctdet_{split}.json"
        if not stage1_path.exists():
            raise FileNotFoundError(f"Missing stage-1 annotation file: {stage1_path}")
        stage1_payload = load_json(stage1_path)
        grouped = group_gt_entries(stage1_payload)
        max_images = args.max_train_images if split == "train" else args.max_val_images
        if max_images >= 0:
            grouped = grouped[:max_images]

        split_stats = {
            "images_processed": 0,
            "matched_gt_objects": 0,
            "crops_written": 0,
            "detector_crops": 0,
            "gt_fallback_crops": 0,
            "raw_object_match_failures": 0,
        }

        for record in grouped:
            image_info = record["image"]
            gt_anns = record["annotations"]
            relative_image = str(image_info["file_name"]).replace("\\", "/")
            image_path = raw_root / relative_image
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            raw_objects = load_raw_frame_objects(
                raw_root=raw_root,
                relative_image_path=relative_image,
                padding_ratio=padding_ratio,
                min_side=min_side,
            )
            gt_entries = match_raw_objects_to_gt(raw_objects=raw_objects, gt_anns=gt_anns)
            if not gt_entries:
                split_stats["raw_object_match_failures"] += len(gt_anns)
                continue

            ret = detector.run(image)
            detections = ctdet_detections_to_array(ret["results"].get(1, []))
            predictions = [
                {
                    "bbox_xyxy": [float(v) for v in det[:4]],
                    "score": float(det[4]),
                }
                for det in detections
            ]
            matched = match_predictions_to_gt(
                gt_entries=gt_entries,
                predictions=predictions,
                score_thresh=args.score_thresh,
                match_iou_thresh=args.match_iou_thresh,
                allow_gt_fallback=args.allow_gt_fallback,
            )
            split_stats["images_processed"] += 1
            split_stats["matched_gt_objects"] += len(matched)

            for item in matched:
                raw_object = item["raw_object"]
                selected_bbox_xyxy = [float(v) for v in item["selected_bbox_xyxy"]]
                expanded_bbox_xyxy = expand_bbox_xyxy(
                    bbox_xyxy=selected_bbox_xyxy,
                    left=args.expand_left,
                    right=args.expand_right,
                    top=args.expand_top,
                    bottom=args.expand_bottom,
                )
                crop_xyxy = (
                    int(math.floor(expanded_bbox_xyxy[0])),
                    int(math.floor(expanded_bbox_xyxy[1])),
                    int(math.ceil(expanded_bbox_xyxy[2])),
                    int(math.ceil(expanded_bbox_xyxy[3])),
                )
                crop_image = crop_with_padding(image, crop_xyxy)

                scene, stem = scene_and_stem(relative_image)
                crop_relpath = f"{split}/{scene}/{stem}_{raw_object['obj_idx']}.jpg"
                crop_out_path = crop_image_root / crop_relpath
                crop_out_path.parent.mkdir(parents=True, exist_ok=True)
                if args.overwrite_crops or not crop_out_path.exists():
                    if not cv2.imwrite(str(crop_out_path), crop_image):
                        raise RuntimeError(f"Failed to write crop image: {crop_out_path}")

                shifted_keypoints = shift_keypoints_to_crop(raw_object["keypoints"], crop_xyxy)
                crop_bbox_xywh = xyxy_to_xywh_list(
                    [
                        selected_bbox_xyxy[0] - crop_xyxy[0],
                        selected_bbox_xyxy[1] - crop_xyxy[1],
                        selected_bbox_xyxy[2] - crop_xyxy[0],
                        selected_bbox_xyxy[3] - crop_xyxy[1],
                    ]
                )

                crop_image_id = image_id_state[split]
                image_id_state[split] += 1
                stage2_payloads[split]["images"].append(
                    {
                        "id": crop_image_id,
                        "file_name": crop_relpath,
                        "width": int(crop_image.shape[1]),
                        "height": int(crop_image.shape[0]),
                    }
                )
                stage2_payloads[split]["annotations"].append(
                    {
                        "id": ann_id_state[split],
                        "image_id": crop_image_id,
                        "category_id": 1,
                        "bbox": crop_bbox_xywh,
                        "area": float(crop_bbox_xywh[2] * crop_bbox_xywh[3]),
                        "iscrowd": 0,
                        "num_keypoints": int(raw_object["visible"]),
                        "keypoints": shifted_keypoints,
                    }
                )
                ann_id_state[split] += 1
                manifests[split].append(
                    {
                        "split": split,
                        "instance_id": raw_object["instance_id"],
                        "source_image_path": str(image_path),
                        "source_image_relpath": relative_image,
                        "crop_image_path": str(crop_out_path),
                        "crop_image_relpath": crop_relpath,
                        "gt_bbox_xyxy": raw_object["gt_bbox_xyxy"],
                        "gt_bbox_xywh": raw_object["gt_bbox_xywh"],
                        "detector_bbox_xyxy": item["detector_bbox_xyxy"],
                        "selected_bbox_xyxy": selected_bbox_xyxy,
                        "selected_bbox_xywh": xyxy_to_xywh_list(selected_bbox_xyxy),
                        "expand_bbox_xyxy": expanded_bbox_xyxy,
                        "expand_bbox_xywh": xyxy_to_xywh_list(expanded_bbox_xyxy),
                        "score": float(item["score"]),
                        "matched_iou": float(item["matched_iou"]),
                        "crop_source": item["crop_source"],
                    }
                )
                split_stats["crops_written"] += 1
                if item["crop_source"] == "detector":
                    split_stats["detector_crops"] += 1
                else:
                    split_stats["gt_fallback_crops"] += 1

        summary["splits"][split] = split_stats
        (output_ann_dir / f"carfusion_kpbox_crop_hp_{split}.json").write_text(
            json.dumps(stage2_payloads[split]),
            encoding="utf-8",
        )
        (output_ann_dir / f"carfusion_detector_crop_manifest_{split}.json").write_text(
            json.dumps(manifests[split], indent=2),
            encoding="utf-8",
        )

    (output_ann_dir / "carfusion_kpbox_crop_hp_vis200.txt").write_text(
        "\n".join(image["file_name"] for image in stage2_payloads["val"]["images"][: max(args.vis_count, 0)])
        + ("\n" if stage2_payloads["val"]["images"] else ""),
        encoding="utf-8",
    )
    (output_ann_dir / "carfusion_detector_crop_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
