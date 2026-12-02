from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2

from handoff_common import REPO_ROOT, ensure_dir, resolve_path
from prepare_carfusion_two_stage import (
    build_keypoint_vector,
    crop_with_padding,
    make_stage2_categories,
    parse_bb_labels,
    parse_gt_points,
)


DEFAULT_RAW_ROOT = Path(r"D:\data\carfusion")
DEFAULT_STAGE1_ANN_DIR = REPO_ROOT / "annotations" / "carfusion_kpbox"
DEFAULT_OUTPUT_ANN_DIR = REPO_ROOT / "annotations" / "carfusion_kpbox_margin_crop_hp"
DEFAULT_CROP_IMAGE_ROOT = Path(r"D:\data\carfusion_kpbox_margin_crop_hp_crops") / "images"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build a crop-only CarFusion keypoint dataset from the existing stage-1 kpbox bbox labels. "
            "Each crop expands the stored bbox by asymmetric margins before shifting the raw keypoints."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT, help="Raw CarFusion root containing scene folders.")
    parser.add_argument(
        "--stage1-ann-dir",
        type=Path,
        default=DEFAULT_STAGE1_ANN_DIR,
        help="Directory containing carfusion_kpbox_ctdet_[train|val].json.",
    )
    parser.add_argument(
        "--output-ann-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ANN_DIR,
        help="Directory where carfusion_kpbox_crop_hp_[train|val].json will be written.",
    )
    parser.add_argument("--crop-image-root", type=Path, default=DEFAULT_CROP_IMAGE_ROOT, help="Directory where the margin crops will be saved.")
    parser.add_argument("--left-margin", type=float, default=0.10, help="Extra width ratio added to the left side.")
    parser.add_argument("--right-margin", type=float, default=0.10, help="Extra width ratio added to the right side.")
    parser.add_argument("--top-margin", type=float, default=0.10, help="Extra height ratio added to the top side.")
    parser.add_argument("--bottom-margin", type=float, default=0.20, help="Extra height ratio added to the bottom side.")
    parser.add_argument("--vis-count", type=int, default=200, help="How many validation crops to reserve for periodic visualization.")
    parser.add_argument("--overwrite-crops", action="store_true", help="Rewrite crop images even if they already exist.")
    parser.add_argument("--max-frames", type=int, default=-1, help="Optional frame limit for smoke tests.")
    return parser.parse_args()


def load_stage1_split(path: Path) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    images_by_id = {int(image_info["id"]): image_info for image_info in payload.get("images", [])}
    annotations_by_image: dict[str, list[dict]] = {}
    for ann in sorted(payload.get("annotations", []), key=lambda ann: (int(ann["image_id"]), int(ann["id"]))):
        image_info = images_by_id.get(int(ann["image_id"]))
        if image_info is None:
            continue
        relative_path = str(image_info["file_name"]).replace("\\", "/")
        annotations_by_image.setdefault(relative_path, []).append(ann)
    return images_by_id, annotations_by_image


def expand_bbox_xyxy(
    bbox_xywh: list[float],
    left_margin: float,
    right_margin: float,
    top_margin: float,
    bottom_margin: float,
) -> tuple[int, int, int, int]:
    x0 = float(bbox_xywh[0])
    y0 = float(bbox_xywh[1])
    width = max(float(bbox_xywh[2]), 1.0)
    height = max(float(bbox_xywh[3]), 1.0)
    x1 = x0 + width
    y1 = y0 + height
    crop_x0 = int(math.floor(x0 - width * left_margin))
    crop_y0 = int(math.floor(y0 - height * top_margin))
    crop_x1 = int(math.ceil(x1 + width * right_margin))
    crop_y1 = int(math.ceil(y1 + height * bottom_margin))
    if crop_x1 <= crop_x0:
        crop_x1 = crop_x0 + 1
    if crop_y1 <= crop_y0:
        crop_y1 = crop_y0 + 1
    return crop_x0, crop_y0, crop_x1, crop_y1


def main():
    args = parse_args()
    raw_root = resolve_path(args.raw_root)
    stage1_ann_dir = resolve_path(args.stage1_ann_dir)
    output_ann_dir = ensure_dir(args.output_ann_dir)
    crop_image_root = ensure_dir(args.crop_image_root)

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw CarFusion root does not exist: {raw_root}")

    train_ann_path = stage1_ann_dir / "carfusion_kpbox_ctdet_train.json"
    val_ann_path = stage1_ann_dir / "carfusion_kpbox_ctdet_val.json"
    if not train_ann_path.exists() or not val_ann_path.exists():
        raise FileNotFoundError(
            "Stage-1 annotation files are missing under {}.".format(stage1_ann_dir)
        )

    _, train_stage1 = load_stage1_split(train_ann_path)
    _, val_stage1 = load_stage1_split(val_ann_path)
    stage1_maps = {"train": train_stage1, "val": val_stage1}
    required_images = set(train_stage1) | set(val_stage1)

    stage2 = {
        "train": {"images": [], "annotations": [], "categories": make_stage2_categories()},
        "val": {"images": [], "annotations": [], "categories": make_stage2_categories()},
    }
    counters = {
        "image_id": {"train": 1, "val": 1},
        "ann_id": {"train": 1, "val": 1},
    }
    vis_images: list[str] = []
    stats = {
        "frames_scanned": 0,
        "frames_used": 0,
        "car_objects": 0,
        "skipped_missing_files": 0,
        "skipped_no_visible_keypoints": 0,
    }

    scene_dirs = sorted(path for path in raw_root.iterdir() if path.is_dir() and path.name.startswith("car_"))
    for scene_dir in scene_dirs:
        bb_dir = scene_dir / "bb"
        gt_dir = scene_dir / "gt"
        image_dir = scene_dir / "images_jpg"
        for bb_path in sorted(bb_dir.glob("*.txt")):
            if args.max_frames > 0 and stats["frames_scanned"] >= args.max_frames:
                break
            stats["frames_scanned"] += 1
            gt_path = gt_dir / bb_path.name
            image_path = image_dir / f"{bb_path.stem}.jpg"
            relative_full_image = f"{scene_dir.name}/images_jpg/{image_path.name}".replace("\\", "/")
            if relative_full_image not in required_images:
                continue
            if not gt_path.exists() or not image_path.exists():
                stats["skipped_missing_files"] += 1
                continue
            if stats["frames_scanned"] % 500 == 0:
                print(
                    "prepare margin crops: scanned={} used={} objects={}".format(
                        stats["frames_scanned"], stats["frames_used"], stats["car_objects"]
                    ),
                    flush=True,
                )

            labels = parse_bb_labels(bb_path)
            gt_points = parse_gt_points(gt_path, len(labels))
            frame_objects: list[tuple[int, list[float], int]] = []
            for obj_idx, label in enumerate(labels):
                if label != "car":
                    continue
                keypoints, visible = build_keypoint_vector(gt_points.get(obj_idx, []))
                if visible <= 0:
                    stats["skipped_no_visible_keypoints"] += 1
                    continue
                frame_objects.append((obj_idx, keypoints, visible))

            split = "train" if relative_full_image in train_stage1 else "val"
            stage1_anns = stage1_maps[split].get(relative_full_image, [])
            if len(frame_objects) != len(stage1_anns):
                raise ValueError(
                    "Object count mismatch for {}: raw={} stage1={}".format(
                        relative_full_image, len(frame_objects), len(stage1_anns)
                    )
                )
            if not frame_objects:
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                stats["skipped_missing_files"] += 1
                continue

            stats["frames_used"] += 1
            for (obj_idx, keypoints, visible), stage1_ann in zip(frame_objects, stage1_anns):
                bbox_xywh = [float(value) for value in stage1_ann["bbox"]]
                crop_xyxy = expand_bbox_xyxy(
                    bbox_xywh=bbox_xywh,
                    left_margin=args.left_margin,
                    right_margin=args.right_margin,
                    top_margin=args.top_margin,
                    bottom_margin=args.bottom_margin,
                )
                crop_image = crop_with_padding(image, crop_xyxy)
                crop_rel_path = f"{scene_dir.name}/{bb_path.stem}_{obj_idx}.jpg".replace("\\", "/")
                crop_out_path = crop_image_root / crop_rel_path
                crop_out_path.parent.mkdir(parents=True, exist_ok=True)
                if args.overwrite_crops or not crop_out_path.exists():
                    if not cv2.imwrite(str(crop_out_path), crop_image):
                        raise RuntimeError(f"Failed to write crop image: {crop_out_path}")

                shifted_keypoints: list[float] = []
                for kp_idx in range(0, len(keypoints), 3):
                    px = float(keypoints[kp_idx])
                    py = float(keypoints[kp_idx + 1])
                    vis = int(keypoints[kp_idx + 2])
                    if vis > 0:
                        shifted_keypoints.extend([px - crop_xyxy[0], py - crop_xyxy[1], vis])
                    else:
                        shifted_keypoints.extend([0.0, 0.0, 0])

                crop_bbox_xywh = [
                    float(bbox_xywh[0] - crop_xyxy[0]),
                    float(bbox_xywh[1] - crop_xyxy[1]),
                    float(bbox_xywh[2]),
                    float(bbox_xywh[3]),
                ]
                image_id = counters["image_id"][split]
                counters["image_id"][split] += 1
                stage2[split]["images"].append(
                    {
                        "id": image_id,
                        "file_name": crop_rel_path,
                        "width": int(crop_image.shape[1]),
                        "height": int(crop_image.shape[0]),
                    }
                )
                stage2[split]["annotations"].append(
                    {
                        "id": counters["ann_id"][split],
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": crop_bbox_xywh,
                        "area": float(crop_bbox_xywh[2] * crop_bbox_xywh[3]),
                        "iscrowd": 0,
                        "num_keypoints": int(visible),
                        "keypoints": shifted_keypoints,
                    }
                )
                counters["ann_id"][split] += 1
                stats["car_objects"] += 1
                if split == "val" and len(vis_images) < max(args.vis_count, 0):
                    vis_images.append(crop_rel_path)
        if args.max_frames > 0 and stats["frames_scanned"] >= args.max_frames:
            break

    for split in ("train", "val"):
        (output_ann_dir / f"carfusion_kpbox_crop_hp_{split}.json").write_text(
            json.dumps(stage2[split]),
            encoding="utf-8",
        )

    (output_ann_dir / "carfusion_kpbox_crop_hp_vis200.txt").write_text(
        "\n".join(vis_images) + ("\n" if vis_images else ""),
        encoding="utf-8",
    )
    summary = {
        **stats,
        "raw_root": str(raw_root),
        "stage1_ann_dir": str(stage1_ann_dir),
        "output_ann_dir": str(output_ann_dir),
        "crop_image_root": str(crop_image_root),
        "margins": {
            "left": args.left_margin,
            "right": args.right_margin,
            "top": args.top_margin,
            "bottom": args.bottom_margin,
        },
        "stage2": {
            split: {
                "images": len(stage2[split]["images"]),
                "annotations": len(stage2[split]["annotations"]),
            }
            for split in ("train", "val")
        },
        "visualization_list": str(output_ann_dir / "carfusion_kpbox_crop_hp_vis200.txt"),
    }
    (output_ann_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "prepare margin crops done: train_images={} val_images={} train_annotations={} val_annotations={}".format(
            len(stage2["train"]["images"]),
            len(stage2["val"]["images"]),
            len(stage2["train"]["annotations"]),
            len(stage2["val"]["annotations"]),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
