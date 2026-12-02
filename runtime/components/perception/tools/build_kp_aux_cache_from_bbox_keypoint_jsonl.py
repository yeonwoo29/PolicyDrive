#!/usr/bin/env python3
"""Build Perception keypoint-aux cache from 2ddet bbox+keypoint JSONL.

The output NPZ schema matches mmdet3d/datasets/pipelines/aux_loading.py:
  bboxes: (N, 4)
  restored_keypoints: (N, 12, 2), in autoencoder semantic order
  clip_raw: (N, 13)
  scores: (N,)
  restoration_gate: (N, 12)
  prev_bboxes: (N, 4)
  prev_keypoints: (N, 12, 2)
  prev_scores: (N,)
  temporal_valid: (N,)
  temporal_quality: (N,)
  match_ious: (N,)
  center_ratios: (N,)
  time_deltas: (N,), seconds
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np


REORDER_TO_AUTOENCODER = [10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--infos-pkl", type=Path, nargs="*", default=[])
    parser.add_argument("--min-bbox-score", type=float, default=0.20)
    parser.add_argument("--min-keypoint-score", type=float, default=0.0)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--score-mode", choices=["bbox", "keypoint", "product"], default="bbox")
    parser.add_argument(
        "--add-prev-frame-features",
        action="store_true",
        help="Attach previous-frame match, motion, and consistency features to each detection without filtering it.",
    )
    parser.add_argument(
        "--require-prev-frame-match",
        action="store_true",
        help="Keep only detections whose bbox matches a detection in the previous frame of the same scene/camera.",
    )
    parser.add_argument("--prev-match-iou", type=float, default=0.10)
    parser.add_argument("--prev-match-center-ratio", type=float, default=0.35)
    parser.add_argument("--prev-max-time-gap-sec", type=float, default=1.5)
    parser.add_argument("--empty-for-missing", action="store_true")
    parser.add_argument("--log-every", type=int, default=10000)
    return parser.parse_args()


def to_local_path(path_value: str) -> Path:
    if path_value.startswith("/mnt/") and len(path_value) > 6:
        parts = PurePosixPath(path_value).parts
        return Path(parts[2].upper() + ":\\", *parts[3:])
    return Path(path_value)


def normalize_source_name(path_value: str) -> str:
    path_value = path_value.replace("\\", "/")
    marker = "samples/"
    if marker in path_value:
        return path_value[path_value.index(marker) :]
    return path_value.lstrip("/")


def cache_path_for_source(output_root: Path, source_name: str) -> Path:
    return output_root / Path(normalize_source_name(source_name)).with_suffix(".npz")


def scene_camera_key(row: dict, source_name: str) -> tuple[str, str]:
    basename = Path(source_name).name
    scene_name = basename.split("__")[0] if "__" in basename else basename
    camera_name = str(row.get("camera_name") or Path(source_name).parent.name)
    return scene_name, camera_name


def timestamp_from_source(source_name: str) -> int:
    match = re.search(r"__(\d+)\.jpg$", source_name)
    return int(match.group(1)) if match else -1


def load_wanted_sources(infos_paths: Iterable[Path]) -> set[str] | None:
    infos_paths = [path for path in infos_paths if path]
    if not infos_paths:
        return None
    wanted: set[str] = set()
    for infos_path in infos_paths:
        with infos_path.open("rb") as handle:
            payload = pickle.load(handle)
        infos = payload["infos"] if isinstance(payload, dict) and "infos" in payload else payload
        for info in infos:
            for cam in info.get("cams", {}).values():
                data_path = cam.get("data_path")
                if data_path:
                    wanted.add(normalize_source_name(str(data_path)))
    return wanted


def empty_payload() -> dict[str, np.ndarray]:
    return {
        "bboxes": np.zeros((0, 4), dtype=np.float32),
        "restored_keypoints": np.zeros((0, 12, 2), dtype=np.float32),
        "clip_raw": np.zeros((0, 13), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "restoration_gate": np.zeros((0, 12), dtype=np.float32),
        "prev_bboxes": np.zeros((0, 4), dtype=np.float32),
        "prev_keypoints": np.zeros((0, 12, 2), dtype=np.float32),
        "prev_scores": np.zeros((0,), dtype=np.float32),
        "temporal_valid": np.zeros((0,), dtype=np.float32),
        "temporal_quality": np.zeros((0,), dtype=np.float32),
        "match_ious": np.zeros((0,), dtype=np.float32),
        "center_ratios": np.zeros((0,), dtype=np.float32),
        "time_deltas": np.zeros((0,), dtype=np.float32),
    }


def parse_keypoints(det: dict) -> np.ndarray | None:
    raw = det.get("keypoints_xy")
    if raw is None and det.get("keypoints"):
        raw = [[item.get("x"), item.get("y")] for item in det["keypoints"]]
    if raw is None or len(raw) != 12:
        return None
    points = np.asarray(raw, dtype=np.float32)
    if points.shape != (12, 2) or not np.isfinite(points).all():
        return None
    return points[REORDER_TO_AUTOENCODER]


def parse_clip_raw(det: dict) -> np.ndarray:
    for key in ("clip_raw", "clip_cosine_similarity", "cosine_similarity"):
        value = det.get(key)
        if isinstance(value, list) and len(value) >= 13:
            return np.asarray(value[:13], dtype=np.float32)
        if isinstance(value, dict):
            values = []
            for raw_value in value.values():
                if isinstance(raw_value, (int, float)):
                    values.append(float(raw_value))
            if len(values) >= 13:
                return np.asarray(values[:13], dtype=np.float32)
    return np.zeros((13,), dtype=np.float32)


def combined_score(det: dict, mode: str) -> float:
    bbox_score = float(det.get("bbox_score") or det.get("score") or 0.0)
    keypoint_score = det.get("keypoint_score")
    keypoint_score = float(keypoint_score) if keypoint_score is not None else bbox_score
    if mode == "keypoint":
        return keypoint_score
    if mode == "product":
        return bbox_score * keypoint_score
    return bbox_score


def build_items(row: dict, args: argparse.Namespace) -> list[dict]:
    items = []
    for det in row.get("detections", []):
        bbox_score = float(det.get("bbox_score") or det.get("score") or 0.0)
        keypoint_score = det.get("keypoint_score")
        keypoint_score = float(keypoint_score) if keypoint_score is not None else 0.0
        if bbox_score < args.min_bbox_score or keypoint_score < args.min_keypoint_score:
            continue
        points = parse_keypoints(det)
        if points is None:
            continue
        bbox = np.asarray(det.get("bbox_xyxy") or det.get("stage2_bbox_xyxy"), dtype=np.float32)
        if bbox.shape != (4,) or not np.isfinite(bbox).all():
            continue
        score = combined_score(det, args.score_mode)
        items.append(
            {
                "score": score,
                "bbox": bbox,
                "keypoints": points,
                "clip_raw": parse_clip_raw(det),
            }
        )
    items.sort(key=lambda item: item["score"], reverse=True)
    return items


def bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def center_distance_ratio(box_a: np.ndarray, box_b: np.ndarray) -> float:
    center_a = np.asarray([(box_a[0] + box_a[2]) * 0.5, (box_a[1] + box_a[3]) * 0.5], dtype=np.float32)
    center_b = np.asarray([(box_b[0] + box_b[2]) * 0.5, (box_b[1] + box_b[3]) * 0.5], dtype=np.float32)
    width = max(float(box_a[2] - box_a[0]), 1.0)
    height = max(float(box_a[3] - box_a[1]), 1.0)
    return float(np.linalg.norm(center_a - center_b) / max(width, height))


def has_prev_match(
    bbox: np.ndarray,
    prev_items: list[dict],
    min_iou: float,
    max_center_ratio: float,
) -> bool:
    for prev_item in prev_items:
        prev_bbox = prev_item["bbox"]
        if bbox_iou(bbox, prev_bbox) >= min_iou:
            return True
        if center_distance_ratio(bbox, prev_bbox) <= max_center_ratio:
            return True
    return False


def match_quality(iou: float, center_ratio: float, max_center_ratio: float) -> float:
    center_quality = max(0.0, 1.0 - center_ratio / max(max_center_ratio, 1e-6))
    return max(float(iou), float(center_quality))


def find_best_prev_match(
    bbox: np.ndarray,
    prev_items: list[dict],
    args: argparse.Namespace,
) -> tuple[dict | None, float, float, float]:
    best_item = None
    best_iou = 0.0
    best_center_ratio = 0.0
    best_quality = 0.0
    for prev_item in prev_items:
        prev_bbox = prev_item["bbox"]
        iou = bbox_iou(bbox, prev_bbox)
        center_ratio = center_distance_ratio(bbox, prev_bbox)
        is_match = iou >= args.prev_match_iou or center_ratio <= args.prev_match_center_ratio
        if not is_match:
            continue
        quality = match_quality(iou, center_ratio, args.prev_match_center_ratio)
        if quality > best_quality:
            best_item = prev_item
            best_iou = iou
            best_center_ratio = center_ratio
            best_quality = quality
    return best_item, best_iou, best_center_ratio, best_quality


def attach_previous_frame_features(
    items: list[dict],
    prev_items: list[dict] | None,
    dt_sec: float,
    args: argparse.Namespace,
) -> tuple[list[dict], int]:
    enriched = []
    matched_count = 0
    for item in items:
        item = dict(item)
        prev_item = None
        match_iou = 0.0
        center_ratio = 0.0
        temporal_quality = 0.0
        if prev_items is not None:
            prev_item, match_iou, center_ratio, temporal_quality = find_best_prev_match(item["bbox"], prev_items, args)

        if prev_item is None:
            item.update(
                {
                    "prev_bbox": np.zeros((4,), dtype=np.float32),
                    "prev_keypoints": np.zeros((12, 2), dtype=np.float32),
                    "prev_score": 0.0,
                    "temporal_valid": 0.0,
                    "temporal_quality": 0.0,
                    "match_iou": 0.0,
                    "center_ratio": 0.0,
                    "time_delta": 0.0,
                }
            )
        else:
            matched_count += 1
            item.update(
                {
                    "prev_bbox": prev_item["bbox"],
                    "prev_keypoints": prev_item["keypoints"],
                    "prev_score": prev_item["score"],
                    "temporal_valid": 1.0,
                    "temporal_quality": temporal_quality,
                    "match_iou": match_iou,
                    "center_ratio": center_ratio,
                    "time_delta": dt_sec,
                }
            )
        enriched.append(item)
    return enriched, matched_count


def filter_items_by_previous_frame(
    items: list[dict],
    prev_items: list[dict] | None,
    args: argparse.Namespace,
) -> list[dict]:
    if prev_items is None:
        return []
    return [
        item
        for item in items
        if has_prev_match(
            item["bbox"],
            prev_items,
            min_iou=args.prev_match_iou,
            max_center_ratio=args.prev_match_center_ratio,
        )
    ]


def payload_from_items(items: list[dict], topk: int) -> dict[str, np.ndarray]:
    if not items:
        return empty_payload()

    items = items[:topk]
    return {
        "bboxes": np.stack([item["bbox"] for item in items], axis=0).astype(np.float32),
        "restored_keypoints": np.stack([item["keypoints"] for item in items], axis=0).astype(np.float32),
        "clip_raw": np.stack([item["clip_raw"] for item in items], axis=0).astype(np.float32),
        "scores": np.asarray([item["score"] for item in items], dtype=np.float32),
        "restoration_gate": np.zeros((len(items), 12), dtype=np.float32),
        "prev_bboxes": np.stack([item.get("prev_bbox", np.zeros((4,), dtype=np.float32)) for item in items], axis=0).astype(np.float32),
        "prev_keypoints": np.stack(
            [item.get("prev_keypoints", np.zeros((12, 2), dtype=np.float32)) for item in items],
            axis=0,
        ).astype(np.float32),
        "prev_scores": np.asarray([item.get("prev_score", 0.0) for item in items], dtype=np.float32),
        "temporal_valid": np.asarray([item.get("temporal_valid", 0.0) for item in items], dtype=np.float32),
        "temporal_quality": np.asarray([item.get("temporal_quality", 0.0) for item in items], dtype=np.float32),
        "match_ious": np.asarray([item.get("match_iou", 0.0) for item in items], dtype=np.float32),
        "center_ratios": np.asarray([item.get("center_ratio", 0.0) for item in items], dtype=np.float32),
        "time_deltas": np.asarray([item.get("time_delta", 0.0) for item in items], dtype=np.float32),
    }


def build_payload(row: dict, args: argparse.Namespace) -> dict[str, np.ndarray]:
    return payload_from_items(build_items(row, args), args.topk)


def write_payload(output_root: Path, source_name: str, payload: dict[str, np.ndarray]) -> None:
    out_path = cache_path_for_source(output_root, source_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def build_temporal_rows(args: argparse.Namespace, wanted: set[str] | None) -> dict[str, dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    with args.jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source_name = normalize_source_name(str(row.get("source_file_name") or row.get("source_image_path") or ""))
            key = scene_camera_key(row, source_name)
            groups.setdefault(key, []).append(
                {
                    "source_name": source_name,
                    "timestamp": timestamp_from_source(source_name),
                    "wanted": wanted is None or source_name in wanted,
                    "items": build_items(row, args),
                }
            )

    rows: dict[str, dict] = {}
    max_gap = int(args.prev_max_time_gap_sec * 1_000_000)
    for frames in groups.values():
        frames.sort(key=lambda frame: frame["timestamp"])
        for index, frame in enumerate(frames):
            prev_items = None
            dt_sec = 0.0
            if index > 0:
                prev_frame = frames[index - 1]
                if frame["timestamp"] >= 0 and prev_frame["timestamp"] >= 0:
                    dt_us = frame["timestamp"] - prev_frame["timestamp"]
                    if dt_us <= max_gap:
                        prev_items = prev_frame["items"]
                        dt_sec = max(float(dt_us) / 1_000_000.0, 0.0)
                else:
                    prev_items = prev_frame["items"]
                    dt_sec = 0.0
            if frame["wanted"]:
                temporal_items, temporal_matches = attach_previous_frame_features(frame["items"], prev_items, dt_sec, args)
                rows[frame["source_name"]] = {
                    "items": frame["items"],
                    "temporal_items": temporal_items,
                    "filtered_items": [item for item in temporal_items if item.get("temporal_valid", 0.0) > 0.0],
                    "has_prev_frame": prev_items is not None,
                    "temporal_matches": temporal_matches,
                }
    return rows


def main() -> None:
    args = parse_args()
    wanted = load_wanted_sources(args.infos_pkl)
    args.output_root.mkdir(parents=True, exist_ok=True)

    stats = {
        "rows_seen": 0,
        "rows_matched_filter": 0,
        "npz_written": 0,
        "detections_written": 0,
        "detections_before_prev_filter": 0,
        "detections_removed_by_prev_filter": 0,
        "rows_without_prev_frame": 0,
        "empty_written": 0,
        "add_prev_frame_features": args.add_prev_frame_features,
        "wanted_sources": len(wanted) if wanted is not None else None,
        "require_prev_frame_match": args.require_prev_frame_match,
        "prev_match_iou": args.prev_match_iou,
        "prev_match_center_ratio": args.prev_match_center_ratio,
        "prev_max_time_gap_sec": args.prev_max_time_gap_sec,
        "detections_temporal_matched": 0,
    }
    written_sources: set[str] = set()

    if args.add_prev_frame_features or args.require_prev_frame_match:
        temporal_rows = build_temporal_rows(args, wanted)
        stats["rows_seen"] = len(temporal_rows) if wanted is not None else stats["rows_seen"]
        for source_name, row in temporal_rows.items():
            stats["rows_matched_filter"] += 1
            items = row["filtered_items"] if args.require_prev_frame_match else row["temporal_items"]
            stats["detections_before_prev_filter"] += len(row["items"])
            stats["detections_removed_by_prev_filter"] += len(row["items"]) - len(items)
            stats["detections_temporal_matched"] += int(row["temporal_matches"])
            if not row["has_prev_frame"]:
                stats["rows_without_prev_frame"] += 1
            payload = payload_from_items(items, args.topk)
            write_payload(args.output_root, source_name, payload)
            written_sources.add(source_name)
            stats["npz_written"] += 1
            stats["detections_written"] += int(payload["scores"].shape[0])
            if payload["scores"].shape[0] == 0:
                stats["empty_written"] += 1
    else:
        with args.jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                stats["rows_seen"] += 1
                source_name = normalize_source_name(str(row.get("source_file_name") or row.get("source_image_path") or ""))
                if wanted is not None and source_name not in wanted:
                    continue
                stats["rows_matched_filter"] += 1

                payload = build_payload(row, args)
                write_payload(args.output_root, source_name, payload)
                written_sources.add(source_name)
                stats["npz_written"] += 1
                stats["detections_written"] += int(payload["scores"].shape[0])
                if payload["scores"].shape[0] == 0:
                    stats["empty_written"] += 1

                if args.log_every > 0 and stats["rows_seen"] % args.log_every == 0:
                    print(json.dumps(stats), flush=True)

    if args.empty_for_missing and wanted is not None:
        for source_name in sorted(wanted - written_sources):
            write_payload(args.output_root, source_name, empty_payload())
            stats["npz_written"] += 1
            stats["empty_written"] += 1

    summary_path = args.output_root / "summary.json"
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    print(f"saved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
