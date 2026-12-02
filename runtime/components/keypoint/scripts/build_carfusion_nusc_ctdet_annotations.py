from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_CARFUSION_ANN_DIR = REPO_ROOT / "annotations" / "carfusion_kpbox"
DEFAULT_NUSCENES_MANIFEST = Path("/data/nuscene/exports/vehicle_crops_trainval_6view_manifest.jsonl")
DEFAULT_OUTPUT_ANN_DIR = REPO_ROOT / "annotations" / "carfusion_nusc_ctdet"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Merge existing CarFusion stage-1 car bbox annotations with nuScenes car 2D boxes "
            "into 2ddet carfusion_kpbox_ctdet_[train|val].json files."
        )
    )
    parser.add_argument("--carfusion-ann-dir", type=Path, default=DEFAULT_CARFUSION_ANN_DIR)
    parser.add_argument("--nuscenes-manifest", type=Path, default=DEFAULT_NUSCENES_MANIFEST)
    parser.add_argument("--output-ann-dir", type=Path, default=DEFAULT_OUTPUT_ANN_DIR)
    parser.add_argument("--carfusion-image-prefix", default="carfusion")
    parser.add_argument("--nuscenes-image-prefix", default="nuscene")
    parser.add_argument("--nuscenes-category", default="car")
    parser.add_argument("--nuscenes-val-ratio", type=float, default=0.1)
    parser.add_argument("--max-carfusion-train-images", type=int, default=-1)
    parser.add_argument("--max-carfusion-val-images", type=int, default=-1)
    parser.add_argument("--max-nuscenes-train-images", type=int, default=-1)
    parser.add_argument("--max-nuscenes-val-images", type=int, default=-1)
    return parser.parse_args()


def resolve_path(path: Path | str) -> Path:
    return Path(path).expanduser().resolve()


def ensure_dir(path: Path | str) -> Path:
    directory = resolve_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def stable_bucket(key: str) -> float:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def choose_nuscenes_split(sample_token: str, val_ratio: float) -> str:
    return "val" if stable_bucket(sample_token) < val_ratio else "train"


def prefix_relpath(prefix: str, relpath: str) -> str:
    relpath = relpath.replace("\\", "/").lstrip("/")
    prefix = prefix.strip().strip("/")
    if not prefix:
        return relpath
    return f"{prefix}/{relpath}"


def xyxy_to_xywh(bbox_xyxy: list[float] | tuple[float, float, float, float]) -> list[float]:
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]


def is_valid_bbox(bbox_xywh: list[float]) -> bool:
    if bbox_xywh is None or len(bbox_xywh) != 4:
        return False
    return float(bbox_xywh[2]) > 0.0 and float(bbox_xywh[3]) > 0.0


def make_base_payload() -> dict:
    return {
        "info": {},
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "car", "supercategory": "vehicle"}],
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def append_carfusion_split(
    target: dict,
    payload: dict,
    split: str,
    file_prefix: str,
    max_images: int,
    image_id_state: dict[str, int],
    ann_id_state: dict[str, int],
) -> dict:
    image_index = {int(image["id"]): image for image in payload.get("images", [])}
    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        anns_by_image[int(ann["image_id"])].append(ann)

    selected_image_ids: list[int] = []
    for image in payload.get("images", []):
        image_id = int(image["id"])
        if not anns_by_image.get(image_id):
            continue
        selected_image_ids.append(image_id)
        if max_images >= 0 and len(selected_image_ids) >= max_images:
            break

    new_image_id_by_old: dict[int, int] = {}
    for old_image_id in selected_image_ids:
        image = image_index[old_image_id]
        new_image_id = image_id_state[split]
        image_id_state[split] += 1
        new_image_id_by_old[old_image_id] = new_image_id
        target[split]["images"].append(
            {
                "id": new_image_id,
                "file_name": prefix_relpath(file_prefix, image["file_name"]),
                "width": int(image["width"]),
                "height": int(image["height"]),
            }
        )

    ann_count = 0
    for old_image_id in selected_image_ids:
        for ann in anns_by_image.get(old_image_id, []):
            bbox = [float(v) for v in ann["bbox"]]
            if not is_valid_bbox(bbox):
                continue
            new_ann_id = ann_id_state[split]
            ann_id_state[split] += 1
            ann_count += 1
            target[split]["annotations"].append(
                {
                    "id": new_ann_id,
                    "image_id": new_image_id_by_old[old_image_id],
                    "category_id": 1,
                    "bbox": bbox,
                    "area": float(ann.get("area", bbox[2] * bbox[3])),
                    "iscrowd": int(ann.get("iscrowd", 0)),
                }
            )

    return {
        "images": len(selected_image_ids),
        "annotations": ann_count,
        "skipped_images_due_limit": max(0, len(payload.get("images", [])) - len(selected_image_ids)) if max_images >= 0 else 0,
    }


def append_nuscenes_manifest(
    target: dict,
    manifest_path: Path,
    split_val_ratio: float,
    image_prefix: str,
    category_name: str,
    max_train_images: int,
    max_val_images: int,
    image_id_state: dict[str, int],
    ann_id_state: dict[str, int],
) -> dict:
    max_images_by_split = {
        "train": max_train_images,
        "val": max_val_images,
    }
    images_by_split: dict[str, dict[str, dict]] = {
        "train": {},
        "val": {},
    }
    selected_counts = {"train": 0, "val": 0}
    stats = {
        "manifest_rows": 0,
        "category_rows": 0,
        "selected_images": {"train": 0, "val": 0},
        "selected_annotations": {"train": 0, "val": 0},
        "skipped_rows_invalid_bbox": 0,
        "skipped_new_images_due_limit": {"train": 0, "val": 0},
    }

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            stats["manifest_rows"] += 1
            row = json.loads(line)
            if row.get("category_name") != category_name:
                continue
            stats["category_rows"] += 1

            sample_token = str(row.get("sample_token", ""))
            split = choose_nuscenes_split(sample_token=sample_token, val_ratio=split_val_ratio)
            rel_image = prefix_relpath(image_prefix, str(row["source_file_name"]))
            image_record = images_by_split[split].get(rel_image)

            if image_record is None:
                max_images = max_images_by_split[split]
                if max_images >= 0 and selected_counts[split] >= max_images:
                    stats["skipped_new_images_due_limit"][split] += 1
                    continue
                image_size = row.get("image_size", [0, 0])
                width = int(image_size[0]) if len(image_size) >= 1 else 0
                height = int(image_size[1]) if len(image_size) >= 2 else 0
                image_record = {
                    "file_name": rel_image,
                    "width": width,
                    "height": height,
                    "annotations": [],
                }
                images_by_split[split][rel_image] = image_record
                selected_counts[split] += 1

            bbox_xywh = row.get("label_bbox_xywh")
            if bbox_xywh is None:
                bbox_xyxy = row.get("label_bbox_xyxy") or row.get("bbox_xyxy")
                bbox_xywh = xyxy_to_xywh(bbox_xyxy)
            bbox_xywh = [float(v) for v in bbox_xywh]
            if not is_valid_bbox(bbox_xywh):
                stats["skipped_rows_invalid_bbox"] += 1
                continue
            image_record["annotations"].append({"bbox": bbox_xywh, "iscrowd": 0})

    for split in ("train", "val"):
        for image_record in sorted(images_by_split[split].values(), key=lambda item: item["file_name"]):
            new_image_id = image_id_state[split]
            image_id_state[split] += 1
            target[split]["images"].append(
                {
                    "id": new_image_id,
                    "file_name": image_record["file_name"],
                    "width": int(image_record["width"]),
                    "height": int(image_record["height"]),
                }
            )
            stats["selected_images"][split] += 1
            for ann in image_record["annotations"]:
                bbox = ann["bbox"]
                new_ann_id = ann_id_state[split]
                ann_id_state[split] += 1
                target[split]["annotations"].append(
                    {
                        "id": new_ann_id,
                        "image_id": new_image_id,
                        "category_id": 1,
                        "bbox": bbox,
                        "area": float(bbox[2] * bbox[3]),
                        "iscrowd": int(ann.get("iscrowd", 0)),
                    }
                )
                stats["selected_annotations"][split] += 1
    return stats


def write_split_payloads(output_ann_dir: Path, payloads: dict[str, dict]) -> None:
    for split in ("train", "val"):
        payload = payloads[split]
        output_json = output_ann_dir / f"carfusion_kpbox_ctdet_{split}.json"
        output_json.write_text(json.dumps(payload), encoding="utf-8")
        image_list_path = output_ann_dir / f"carfusion_kpbox_ctdet_{split}_images.txt"
        image_list_path.write_text(
            "\n".join(image["file_name"] for image in payload["images"]) + ("\n" if payload["images"] else ""),
            encoding="utf-8",
        )


def main():
    args = parse_args()
    carfusion_ann_dir = resolve_path(args.carfusion_ann_dir)
    nuscenes_manifest = resolve_path(args.nuscenes_manifest)
    output_ann_dir = ensure_dir(args.output_ann_dir)

    for split in ("train", "val"):
        path = carfusion_ann_dir / f"carfusion_kpbox_ctdet_{split}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing CarFusion stage-1 annotation file: {path}")
    if not nuscenes_manifest.exists():
        raise FileNotFoundError(f"Missing nuScenes manifest: {nuscenes_manifest}")

    payloads = {
        "train": make_base_payload(),
        "val": make_base_payload(),
    }
    image_id_state = {"train": 1, "val": 1}
    ann_id_state = {"train": 1, "val": 1}

    carfusion_stats = {}
    for split in ("train", "val"):
        payload = load_json(carfusion_ann_dir / f"carfusion_kpbox_ctdet_{split}.json")
        max_images = args.max_carfusion_train_images if split == "train" else args.max_carfusion_val_images
        carfusion_stats[split] = append_carfusion_split(
            target=payloads,
            payload=payload,
            split=split,
            file_prefix=args.carfusion_image_prefix,
            max_images=max_images,
            image_id_state=image_id_state,
            ann_id_state=ann_id_state,
        )

    nuscenes_stats = append_nuscenes_manifest(
        target=payloads,
        manifest_path=nuscenes_manifest,
        split_val_ratio=args.nuscenes_val_ratio,
        image_prefix=args.nuscenes_image_prefix,
        category_name=args.nuscenes_category,
        max_train_images=args.max_nuscenes_train_images,
        max_val_images=args.max_nuscenes_val_images,
        image_id_state=image_id_state,
        ann_id_state=ann_id_state,
    )

    write_split_payloads(output_ann_dir=output_ann_dir, payloads=payloads)
    (output_ann_dir / "carfusion_kpbox_vis200.txt").write_text(
        "\n".join(image["file_name"] for image in payloads["val"]["images"][:200]) + ("\n" if payloads["val"]["images"] else ""),
        encoding="utf-8",
    )

    summary = {
        "carfusion_ann_dir": str(carfusion_ann_dir),
        "nuscenes_manifest": str(nuscenes_manifest),
        "output_ann_dir": str(output_ann_dir),
        "carfusion_image_prefix": args.carfusion_image_prefix,
        "nuscenes_image_prefix": args.nuscenes_image_prefix,
        "nuscenes_category": args.nuscenes_category,
        "nuscenes_val_ratio": args.nuscenes_val_ratio,
        "limits": {
            "max_carfusion_train_images": args.max_carfusion_train_images,
            "max_carfusion_val_images": args.max_carfusion_val_images,
            "max_nuscenes_train_images": args.max_nuscenes_train_images,
            "max_nuscenes_val_images": args.max_nuscenes_val_images,
        },
        "carfusion": carfusion_stats,
        "nuscenes": nuscenes_stats,
        "merged": {
            split: {
                "images": len(payloads[split]["images"]),
                "annotations": len(payloads[split]["annotations"]),
            }
            for split in ("train", "val")
        },
    }
    (output_ann_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
