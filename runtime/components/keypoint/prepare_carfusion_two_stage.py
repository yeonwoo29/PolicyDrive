from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from handoff_common import KEYPOINT_NAMES, REPO_ROOT, ensure_dir, resolve_path


RAW_KP_ID_TO_DST = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
    6: 5,
    7: 6,
    8: 7,
    10: 8,
    11: 9,
    12: 10,
    13: 11,
}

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

DEFAULT_RAW_ROOT = Path(r"D:\data\carfusion")
DEFAULT_ANN_DIR = REPO_ROOT / "annotations" / "carfusion_kpbox"
DEFAULT_CROP_IMAGE_ROOT = Path(r"D:\data\carfusion_kpbox_crops") / "images"
DEFAULT_EXISTING_SPLIT_ANN_DIR = REPO_ROOT / "annotations"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build a 2-stage CarFusion dataset from raw data. "
            "Stage 1 learns new keypoint-enclosing car boxes; stage 2 learns keypoints on crops from those boxes."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT, help="Raw CarFusion root containing scene folders.")
    parser.add_argument("--ann-dir", type=Path, default=DEFAULT_ANN_DIR, help="Output directory for generated COCO annotations.")
    parser.add_argument("--crop-image-root", type=Path, default=DEFAULT_CROP_IMAGE_ROOT, help="Output directory for generated crop images.")
    parser.add_argument(
        "--existing-split-ann-dir",
        type=Path,
        default=DEFAULT_EXISTING_SPLIT_ANN_DIR,
        help="Directory containing the existing crop train/val annotations used to mirror the split when possible.",
    )
    parser.add_argument("--padding-ratio", type=float, default=0.05, help="Extra padding ratio on each side around the keypoint envelope.")
    parser.add_argument("--min-side", type=float, default=16.0, help="Minimum bbox side length when the visible keypoints collapse too tightly.")
    parser.add_argument("--val-ratio-fallback", type=float, default=0.1, help="Fallback validation split ratio when a frame is not found in the existing split.")
    parser.add_argument("--vis-count", type=int, default=200, help="How many validation full-frame images to reserve for periodic visualization.")
    parser.add_argument("--overwrite-crops", action="store_true", help="Rewrite crop images even if they already exist.")
    parser.add_argument("--max-frames", type=int, default=-1, help="Optional limit for smoke tests.")
    return parser.parse_args()


def map_visibility(raw_vis: int) -> int:
    if raw_vis <= 0:
        return 0
    return 1 if raw_vis == 1 else 2


def parse_bb_labels(path: Path) -> list[str]:
    labels: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        labels.append(line.rsplit(",", 1)[-1].strip().lower())
    return labels


def parse_gt_points(path: Path, num_objects: int) -> dict[int, list[tuple[float, float, int, int]]]:
    per_object: dict[int, list[tuple[float, float, int, int]]] = {idx: [] for idx in range(num_objects)}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        x = float(parts[0])
        y = float(parts[1])
        raw_kp_id = int(float(parts[2]))
        obj_idx = int(float(parts[3]))
        raw_vis = int(float(parts[4]))
        dst_idx = RAW_KP_ID_TO_DST.get(raw_kp_id)
        if dst_idx is None or obj_idx < 0 or obj_idx >= num_objects:
            continue
        vis = map_visibility(raw_vis)
        if vis <= 0:
            continue
        per_object[obj_idx].append((x, y, dst_idx, vis))
    return per_object


def build_keypoint_vector(points: list[tuple[float, float, int, int]]) -> tuple[list[float], int]:
    slots = [[0.0, 0.0, 0] for _ in range(len(KEYPOINT_NAMES))]
    for x, y, dst_idx, vis in points:
        current = slots[dst_idx]
        if vis >= current[2]:
            slots[dst_idx] = [float(x), float(y), int(vis)]
    flattened: list[float] = []
    visible = 0
    for x, y, vis in slots:
        flattened.extend([float(x), float(y), int(vis)])
        if vis > 0:
            visible += 1
    return flattened, visible


def compute_padded_bbox_xywh(keypoints: list[float], padding_ratio: float, min_side: float) -> list[float]:
    xs = []
    ys = []
    for idx in range(0, len(keypoints), 3):
        vis = keypoints[idx + 2]
        if vis > 0:
            xs.append(float(keypoints[idx]))
            ys.append(float(keypoints[idx + 1]))
    if not xs:
        raise ValueError("Cannot build a bbox without any visible keypoints.")
    x0 = min(xs)
    x1 = max(xs)
    y0 = min(ys)
    y1 = max(ys)
    width = max(x1 - x0, 0.0)
    height = max(y1 - y0, 0.0)
    if width < min_side:
        cx = (x0 + x1) / 2.0
        x0 = cx - min_side / 2.0
        x1 = cx + min_side / 2.0
        width = min_side
    if height < min_side:
        cy = (y0 + y1) / 2.0
        y0 = cy - min_side / 2.0
        y1 = cy + min_side / 2.0
        height = min_side
    pad_x = width * padding_ratio
    pad_y = height * padding_ratio
    x0 -= pad_x
    y0 -= pad_y
    x1 += pad_x
    y1 += pad_y
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def xywh_to_xyxy(bbox_xywh: list[float]) -> tuple[float, float, float, float]:
    return (
        float(bbox_xywh[0]),
        float(bbox_xywh[1]),
        float(bbox_xywh[0] + bbox_xywh[2]),
        float(bbox_xywh[1] + bbox_xywh[3]),
    )


def crop_with_padding(image, crop_xyxy: tuple[int, int, int, int]):
    x0, y0, x1, y1 = crop_xyxy
    crop_w = max(1, x1 - x0)
    crop_h = max(1, y1 - y0)
    canvas = np.zeros((crop_h, crop_w, image.shape[2]), dtype=image.dtype)
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(image.shape[1], x1)
    src_y1 = min(image.shape[0], y1)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        canvas[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]
    return canvas


def crop_stem_to_frame_key(stem: str) -> str | None:
    parts = stem.split("_")
    if len(parts) < 4:
        return None
    scene = "_".join(parts[:-3])
    frame = "{}_{}".format(parts[-3], parts[-2])
    return "{}/{}".format(scene, frame)


def load_existing_frame_split(existing_ann_dir: Path) -> tuple[set[str], set[str]]:
    train_path = existing_ann_dir / "carfusion_crop_hp_train.json"
    val_path = existing_ann_dir / "carfusion_crop_hp_val.json"
    if not train_path.exists() or not val_path.exists():
        return set(), set()

    def _load(path: Path) -> set[str]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        frame_keys: set[str] = set()
        for image_info in payload.get("images", []):
            frame_key = crop_stem_to_frame_key(Path(image_info["file_name"]).stem)
            if frame_key is not None:
                frame_keys.add(frame_key)
        return frame_keys

    return _load(train_path), _load(val_path)


def choose_split(
    frame_key: str,
    train_frames: set[str],
    val_frames: set[str],
    val_ratio_fallback: float,
) -> tuple[str, bool]:
    if frame_key in val_frames:
        return "val", False
    if frame_key in train_frames:
        return "train", False
    digest = hashlib.sha1(frame_key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return ("val" if bucket < val_ratio_fallback else "train"), True


def make_stage1_categories() -> list[dict]:
    return [{"id": 1, "name": "car", "supercategory": "vehicle"}]


def make_stage2_categories() -> list[dict]:
    return [
        {
            "id": 1,
            "name": "car",
            "supercategory": "vehicle",
            "keypoints": KEYPOINT_NAMES,
            "skeleton": KEYPOINT_SKELETON,
        }
    ]


def main():
    args = parse_args()
    raw_root = resolve_path(args.raw_root)
    ann_dir = ensure_dir(args.ann_dir)
    crop_image_root = ensure_dir(args.crop_image_root)
    existing_split_ann_dir = resolve_path(args.existing_split_ann_dir)
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw CarFusion root does not exist: {raw_root}")

    existing_train_frames, existing_val_frames = load_existing_frame_split(existing_split_ann_dir)

    stage1 = {
        "train": {"images": [], "annotations": [], "categories": make_stage1_categories()},
        "val": {"images": [], "annotations": [], "categories": make_stage1_categories()},
    }
    stage2 = {
        "train": {"images": [], "annotations": [], "categories": make_stage2_categories()},
        "val": {"images": [], "annotations": [], "categories": make_stage2_categories()},
    }
    stage1_image_ids = {"train": {}, "val": {}}
    counters = {
        "stage1_image_id": {"train": 1, "val": 1},
        "stage1_ann_id": {"train": 1, "val": 1},
        "stage2_image_id": {"train": 1, "val": 1},
        "stage2_ann_id": {"train": 1, "val": 1},
    }
    split_image_lists = {"train": [], "val": []}
    stats = {
        "frames_scanned": 0,
        "frames_with_cars": 0,
        "fallback_split_frames": 0,
        "skipped_missing_image": 0,
        "skipped_no_visible_keypoints": 0,
        "car_objects": 0,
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
            if not gt_path.exists() or not image_path.exists():
                stats["skipped_missing_image"] += 1
                continue

            labels = parse_bb_labels(bb_path)
            gt_points = parse_gt_points(gt_path, len(labels))
            frame_objects: list[tuple[int, list[float], int, list[float]]] = []
            for obj_idx, label in enumerate(labels):
                if label != "car":
                    continue
                keypoints, visible = build_keypoint_vector(gt_points.get(obj_idx, []))
                if visible == 0:
                    stats["skipped_no_visible_keypoints"] += 1
                    continue
                bbox_xywh = compute_padded_bbox_xywh(
                    keypoints,
                    padding_ratio=args.padding_ratio,
                    min_side=args.min_side,
                )
                frame_objects.append((obj_idx, keypoints, visible, bbox_xywh))
            if not frame_objects:
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                stats["skipped_missing_image"] += 1
                continue
            height, width = image.shape[:2]
            relative_full_image = "{}/images_jpg/{}".format(scene_dir.name, image_path.name).replace("\\", "/")
            frame_key = "{}/{}".format(scene_dir.name, bb_path.stem)
            split, used_fallback = choose_split(
                frame_key=frame_key,
                train_frames=existing_train_frames,
                val_frames=existing_val_frames,
                val_ratio_fallback=args.val_ratio_fallback,
            )
            if used_fallback:
                stats["fallback_split_frames"] += 1

            if relative_full_image not in stage1_image_ids[split]:
                image_id = counters["stage1_image_id"][split]
                counters["stage1_image_id"][split] += 1
                stage1_image_ids[split][relative_full_image] = image_id
                stage1[split]["images"].append(
                    {
                        "id": image_id,
                        "file_name": relative_full_image,
                        "width": int(width),
                        "height": int(height),
                    }
                )
                split_image_lists[split].append(relative_full_image)
            else:
                image_id = stage1_image_ids[split][relative_full_image]

            stats["frames_with_cars"] += 1
            for obj_idx, keypoints, visible, bbox_xywh in frame_objects:
                stats["car_objects"] += 1
                stage1[split]["annotations"].append(
                    {
                        "id": counters["stage1_ann_id"][split],
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [float(v) for v in bbox_xywh],
                        "area": float(bbox_xywh[2] * bbox_xywh[3]),
                        "iscrowd": 0,
                    }
                )
                counters["stage1_ann_id"][split] += 1

                x0, y0, x1, y1 = xywh_to_xyxy(bbox_xywh)
                crop_xyxy = (
                    int(math.floor(x0)),
                    int(math.floor(y0)),
                    int(math.ceil(x1)),
                    int(math.ceil(y1)),
                )
                crop_image = crop_with_padding(image, crop_xyxy)
                crop_rel_path = "{}/{}_{}.jpg".format(scene_dir.name, bb_path.stem, obj_idx).replace("\\", "/")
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
                crop_image_id = counters["stage2_image_id"][split]
                counters["stage2_image_id"][split] += 1
                stage2[split]["images"].append(
                    {
                        "id": crop_image_id,
                        "file_name": crop_rel_path,
                        "width": int(crop_image.shape[1]),
                        "height": int(crop_image.shape[0]),
                    }
                )
                stage2[split]["annotations"].append(
                    {
                        "id": counters["stage2_ann_id"][split],
                        "image_id": crop_image_id,
                        "category_id": 1,
                        "bbox": crop_bbox_xywh,
                        "area": float(crop_bbox_xywh[2] * crop_bbox_xywh[3]),
                        "iscrowd": 0,
                        "num_keypoints": int(visible),
                        "keypoints": shifted_keypoints,
                    }
                )
                counters["stage2_ann_id"][split] += 1
        if args.max_frames > 0 and stats["frames_scanned"] >= args.max_frames:
            break

    summary = {
        **stats,
        "raw_root": str(raw_root),
        "ann_dir": str(ann_dir),
        "crop_image_root": str(crop_image_root),
        "padding_ratio": args.padding_ratio,
        "min_side": args.min_side,
        "existing_split_ann_dir": str(existing_split_ann_dir),
        "stage1": {
            split: {
                "images": len(stage1[split]["images"]),
                "annotations": len(stage1[split]["annotations"]),
            }
            for split in ("train", "val")
        },
        "stage2": {
            split: {
                "images": len(stage2[split]["images"]),
                "annotations": len(stage2[split]["annotations"]),
            }
            for split in ("train", "val")
        },
    }

    for split in ("train", "val"):
        (ann_dir / f"carfusion_kpbox_ctdet_{split}.json").write_text(
            json.dumps(stage1[split]),
            encoding="utf-8",
        )
        (ann_dir / f"carfusion_kpbox_crop_hp_{split}.json").write_text(
            json.dumps(stage2[split]),
            encoding="utf-8",
        )
        (ann_dir / f"carfusion_kpbox_ctdet_{split}_images.txt").write_text(
            "\n".join(split_image_lists[split]) + ("\n" if split_image_lists[split] else ""),
            encoding="utf-8",
        )

    vis_images = split_image_lists["val"][: max(args.vis_count, 0)]
    (ann_dir / "carfusion_kpbox_vis200.txt").write_text(
        "\n".join(vis_images) + ("\n" if vis_images else ""),
        encoding="utf-8",
    )
    (ann_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
