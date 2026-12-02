from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

from projects.nusc_occlusion_clip.configs.runtime_paths import CROP_DATASET_ROOT, NUSCENES_ROOT
from projects.nusc_occlusion_clip.utils.io import iter_jsonl

CAMERAS = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]


def load_nuscenes(version: str, dataroot: Path | None = None, verbose: bool = False) -> NuScenes:
    return NuScenes(version=version, dataroot=str(dataroot or NUSCENES_ROOT), verbose=verbose)


def find_existing_manifest(nuscenes_root: Path | None = None) -> tuple[Path, Path]:
    root = Path(nuscenes_root or NUSCENES_ROOT)
    manifest_path = root / "exports" / "vehicle_crops_trainval_6view_manifest.jsonl"
    summary_path = root / "exports" / "vehicle_crops_trainval_6view_manifest.summary.json"
    return manifest_path, summary_path


def crop_dataset_inventory(crop_root: Path | None = None) -> dict[str, Any]:
    root = Path(crop_root or CROP_DATASET_ROOT)
    camera_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    total = 0
    for image_path in root.glob("CAM_*/*/*.jpg"):
        total += 1
        camera_counts[image_path.parts[-3]] += 1
        category_counts[image_path.parts[-2]] += 1
    return {
        "root": str(root),
        "total_images": total,
        "camera_counts": dict(camera_counts),
        "category_counts": dict(category_counts),
    }


def iter_manifest_rows(path: Path, category_name: str | None = None) -> Iterable[dict[str, Any]]:
    for row in iter_jsonl(path):
        if category_name is not None and row.get("category_name") != category_name:
            continue
        yield row


def write_manifest_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_scene_lookup(nusc: NuScenes) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    sample_to_scene: dict[str, str] = {}
    scene_token_to_name: dict[str, str] = {}
    scene_name_to_token: dict[str, str] = {}
    for scene in nusc.scene:
        scene_token_to_name[scene["token"]] = scene["name"]
        scene_name_to_token[scene["name"]] = scene["token"]
    for sample in nusc.sample:
        sample_to_scene[sample["token"]] = sample["scene_token"]
    return sample_to_scene, scene_token_to_name, scene_name_to_token


def official_scene_split_lookup(nusc: NuScenes) -> dict[str, str]:
    splits = create_splits_scenes()
    lookup: dict[str, str] = {}
    for split_name in ("train", "val"):
        for scene_name in splits[split_name]:
            lookup[scene_name] = split_name
    return lookup


def sample_annotations(nusc: NuScenes, sample_token: str) -> list[dict[str, Any]]:
    sample_rec = nusc.get("sample", sample_token)
    return [nusc.get("sample_annotation", ann_token) for ann_token in sample_rec["anns"]]


def normalize_path_string(path_string: str) -> str:
    return str(Path(path_string)).replace("\\", "/")

