#!/usr/bin/env python3
"""Build Perception keypoint-aux cache with simple tracking-memory classes.

This keeps the Perception model/token size unchanged. The tracking-memory signal is
stored in the existing 12-D ``restoration_gate`` slot:
  [existing, new, false, quality, raw_score, age, dt, iou,
   center_quality, existing_conf, new_conf, false_conf]
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from build_kp_aux_cache_from_bbox_keypoint_jsonl import (
    build_items,
    cache_path_for_source,
    center_distance_ratio,
    empty_payload,
    load_wanted_sources,
    match_quality,
    normalize_source_name,
    scene_camera_key,
    timestamp_from_source,
    bbox_iou,
)


CLASS_EXISTING = 0
CLASS_NEW = 1
CLASS_FALSE = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--infos-pkl", type=Path, nargs="*", default=[])
    parser.add_argument("--min-bbox-score", type=float, default=0.10)
    parser.add_argument("--min-keypoint-score", type=float, default=0.0)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--score-mode", choices=["bbox", "keypoint", "product"], default="bbox")
    parser.add_argument("--new-object-score", type=float, default=0.20)
    parser.add_argument("--false-score-floor", type=float, default=0.101)
    parser.add_argument("--false-score-scale", type=float, default=0.35)
    parser.add_argument("--memory-match-iou", type=float, default=0.10)
    parser.add_argument("--memory-match-center-ratio", type=float, default=0.35)
    parser.add_argument("--memory-max-age-sec", type=float, default=1.5)
    parser.add_argument("--memory-age-norm", type=float, default=8.0)
    parser.add_argument("--empty-for-missing", action="store_true")
    return parser.parse_args()


def write_payload(output_root: Path, source_name: str, payload: dict[str, np.ndarray]) -> None:
    out_path = cache_path_for_source(output_root, source_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def tracking_gate(
    cls: int,
    raw_score: float,
    quality: float,
    iou: float,
    center_ratio: float,
    dt_sec: float,
    track_age: int,
    args: argparse.Namespace,
) -> np.ndarray:
    gate = np.zeros((12,), dtype=np.float32)
    gate[cls] = 1.0
    center_quality = max(0.0, 1.0 - center_ratio / max(args.memory_match_center_ratio, 1e-6))
    gate[3] = float(np.clip(quality, 0.0, 1.0))
    gate[4] = float(np.clip(raw_score, 0.0, 1.0))
    gate[5] = float(np.clip(track_age / max(args.memory_age_norm, 1e-6), 0.0, 1.0))
    gate[6] = float(np.clip(dt_sec / max(args.memory_max_age_sec, 1e-6), 0.0, 1.0))
    gate[7] = float(np.clip(iou, 0.0, 1.0))
    gate[8] = float(np.clip(center_quality, 0.0, 1.0))
    gate[9] = gate[0] * gate[3] * gate[4]
    gate[10] = gate[1] * gate[4]
    gate[11] = gate[2] * (1.0 - min(gate[4], 1.0))
    return gate


def payload_from_tracking_items(items: list[dict], topk: int) -> dict[str, np.ndarray]:
    if not items:
        return empty_payload()

    items = sorted(items, key=lambda item: item["score"], reverse=True)[:topk]
    return {
        "bboxes": np.stack([item["bbox"] for item in items], axis=0).astype(np.float32),
        "restored_keypoints": np.stack([item["keypoints"] for item in items], axis=0).astype(np.float32),
        "clip_raw": np.stack([item["clip_raw"] for item in items], axis=0).astype(np.float32),
        "scores": np.asarray([item["score"] for item in items], dtype=np.float32),
        "restoration_gate": np.stack([item["tracking_gate"] for item in items], axis=0).astype(np.float32),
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
        "tracking_classes": np.asarray([item.get("tracking_class", CLASS_FALSE) for item in items], dtype=np.int64),
        "tracking_track_ids": np.asarray([item.get("track_id", -1) for item in items], dtype=np.int64),
    }


def group_jsonl_rows(args: argparse.Namespace, wanted: set[str] | None) -> dict[tuple[str, str], list[dict]]:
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
    for frames in groups.values():
        frames.sort(key=lambda frame: frame["timestamp"])
    return groups


def prune_tracks(tracks: list[dict], timestamp: int, max_gap_us: int) -> list[dict]:
    if timestamp < 0:
        return tracks
    return [track for track in tracks if track["timestamp"] < 0 or timestamp - track["timestamp"] <= max_gap_us]


def greedy_match(items: list[dict], tracks: list[dict], args: argparse.Namespace) -> dict[int, tuple[dict, float, float, float]]:
    candidates = []
    for item_index, item in enumerate(items):
        for track_index, track in enumerate(tracks):
            iou = bbox_iou(item["bbox"], track["bbox"])
            center_ratio = center_distance_ratio(item["bbox"], track["bbox"])
            is_match = iou >= args.memory_match_iou or center_ratio <= args.memory_match_center_ratio
            if not is_match:
                continue
            quality = match_quality(iou, center_ratio, args.memory_match_center_ratio)
            candidates.append((quality, item_index, track_index, iou, center_ratio))

    matched_items: set[int] = set()
    matched_tracks: set[int] = set()
    assignments: dict[int, tuple[dict, float, float, float]] = {}
    for quality, item_index, track_index, iou, center_ratio in sorted(candidates, reverse=True):
        if item_index in matched_items or track_index in matched_tracks:
            continue
        matched_items.add(item_index)
        matched_tracks.add(track_index)
        assignments[item_index] = (tracks[track_index], float(quality), float(iou), float(center_ratio))
    return assignments


def classify_frame(
    frame: dict,
    tracks: list[dict],
    next_track_id: int,
    args: argparse.Namespace,
    stats: dict,
) -> tuple[list[dict], list[dict], int]:
    timestamp = int(frame["timestamp"])
    max_gap_us = int(args.memory_max_age_sec * 1_000_000)
    tracks = prune_tracks(tracks, timestamp, max_gap_us)
    assignments = greedy_match(frame["items"], tracks, args)
    output_items = []

    for item_index, original_item in enumerate(frame["items"]):
        item = dict(original_item)
        raw_score = float(item["score"])
        cls = CLASS_FALSE
        track_id = -1
        quality = 0.0
        iou = 0.0
        center_ratio = 0.0
        dt_sec = 0.0
        track_age = 0
        prev_bbox = np.zeros((4,), dtype=np.float32)
        prev_keypoints = np.zeros((12, 2), dtype=np.float32)
        prev_score = 0.0

        if item_index in assignments:
            track, quality, iou, center_ratio = assignments[item_index]
            cls = CLASS_EXISTING
            track_id = int(track["track_id"])
            prev_bbox = track["bbox"]
            prev_keypoints = track["keypoints"]
            prev_score = float(track["score"])
            track_age = int(track["age"])
            if timestamp >= 0 and track["timestamp"] >= 0:
                dt_sec = max(float(timestamp - int(track["timestamp"])) / 1_000_000.0, 0.0)
            else:
                dt_sec = 0.0
            stats["existing_detections"] += 1
        elif raw_score >= args.new_object_score:
            cls = CLASS_NEW
            track_id = next_track_id
            next_track_id += 1
            stats["new_detections"] += 1
        else:
            cls = CLASS_FALSE
            stats["false_detections"] += 1

        effective_score = raw_score
        if cls == CLASS_FALSE:
            effective_score = max(args.false_score_floor, raw_score * args.false_score_scale)

        item.update(
            {
                "score": effective_score,
                "raw_score": raw_score,
                "tracking_class": cls,
                "track_id": track_id,
                "tracking_gate": tracking_gate(cls, raw_score, quality, iou, center_ratio, dt_sec, track_age, args),
                "prev_bbox": prev_bbox,
                "prev_keypoints": prev_keypoints,
                "prev_score": prev_score,
                "temporal_valid": 1.0 if cls == CLASS_EXISTING else 0.0,
                "temporal_quality": quality if cls == CLASS_EXISTING else 0.0,
                "match_iou": iou,
                "center_ratio": center_ratio,
                "time_delta": dt_sec,
            }
        )
        output_items.append(item)

    updated_tracks = []
    for track in tracks:
        updated_tracks.append(track)
    active_by_id = {int(track["track_id"]): track for track in updated_tracks}
    for item in output_items:
        if item["tracking_class"] == CLASS_FALSE:
            continue
        track_id = int(item["track_id"])
        previous_age = int(active_by_id.get(track_id, {}).get("age", 0))
        active_by_id[track_id] = {
            "track_id": track_id,
            "bbox": item["bbox"],
            "keypoints": item["keypoints"],
            "score": float(item["raw_score"]),
            "timestamp": timestamp,
            "age": previous_age + 1,
        }

    return output_items, list(active_by_id.values()), next_track_id


def write_empty_missing(args: argparse.Namespace, wanted: set[str], written_sources: set[str], stats: dict) -> None:
    if not args.empty_for_missing:
        return
    for source_name in sorted(wanted - written_sources):
        write_payload(args.output_root, source_name, empty_payload())
        stats["npz_written"] += 1
        stats["empty_written"] += 1
        written_sources.add(source_name)


def main() -> None:
    args = parse_args()
    wanted = load_wanted_sources(args.infos_pkl)
    args.output_root.mkdir(parents=True, exist_ok=True)

    stats = {
        "rows_seen": 0,
        "rows_matched_filter": 0,
        "npz_written": 0,
        "detections_written": 0,
        "empty_written": 0,
        "wanted_sources": len(wanted) if wanted is not None else None,
        "min_bbox_score": args.min_bbox_score,
        "new_object_score": args.new_object_score,
        "false_score_floor": args.false_score_floor,
        "memory_match_iou": args.memory_match_iou,
        "memory_match_center_ratio": args.memory_match_center_ratio,
        "memory_max_age_sec": args.memory_max_age_sec,
        "existing_detections": 0,
        "new_detections": 0,
        "false_detections": 0,
    }
    written_sources: set[str] = set()
    groups = group_jsonl_rows(args, wanted)
    stats["rows_seen"] = sum(len(frames) for frames in groups.values())

    for frames in groups.values():
        tracks: list[dict] = []
        next_track_id = 0
        for frame in frames:
            items, tracks, next_track_id = classify_frame(frame, tracks, next_track_id, args, stats)
            if not frame["wanted"]:
                continue
            payload = payload_from_tracking_items(items, args.topk)
            write_payload(args.output_root, frame["source_name"], payload)
            written_sources.add(frame["source_name"])
            stats["rows_matched_filter"] += 1
            stats["npz_written"] += 1
            stats["detections_written"] += int(payload["scores"].shape[0])
            if payload["scores"].shape[0] == 0:
                stats["empty_written"] += 1

    if wanted is not None:
        write_empty_missing(args, wanted, written_sources, stats)

    stats_path = args.output_root / "summary.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
