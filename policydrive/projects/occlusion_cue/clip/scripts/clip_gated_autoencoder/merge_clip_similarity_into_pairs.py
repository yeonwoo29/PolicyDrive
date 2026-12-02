#!/usr/bin/env python3
r"""Merge CLIP raw similarity results into an autoencoder pair dataset.

This utility keeps the original pair JSONL intact and writes a new JSONL with
an additional CLIP score field, typically `clip_cosine_similarity`.

Supported CLIP inputs:
1. JSON with top-level `items` list, where each item contains:
   - `image_path`
   - `cosine_similarity`
2. JSONL / JSON list where each record directly contains:
   - `image_path` or `relative_path`
   - `cosine_similarity` or an already-normalized CLIP score dict/list

Records are matched by basename first. If that is ambiguous, the script falls
back to normalized full path keys.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-jsonl", type=Path, required=True, help="Input pair JSONL or JSON.")
    parser.add_argument("--clip-json", type=Path, required=True, help="CLIP similarity JSON / JSONL.")
    parser.add_argument("--output-jsonl", type=Path, required=True, help="Merged output JSONL / JSON.")
    parser.add_argument("--output-field", type=str, default="clip_cosine_similarity", help="Field name to write into each pair record.")
    parser.add_argument("--image-key-candidates", type=str, nargs="+", default=["relative_path", "image_path", "crop_path"], help="Pair-side path keys checked in order.")
    parser.add_argument("--clip-key-candidates", type=str, nargs="+", default=["image_path", "relative_path", "crop_path"], help="CLIP-side path keys checked in order.")
    parser.add_argument("--allow-missing", action="store_true", help="Write unmatched pair records instead of failing.")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional summary JSON path.")
    return parser


def load_records(path: Path) -> Tuple[List[Dict[str, Any]], bool]:
    if path.suffix.lower() == ".jsonl":
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                records.append(json.loads(line))
        return records, True

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("items"), list):
        return list(payload["items"]), False
    if isinstance(payload, list):
        return list(payload), False
    if isinstance(payload, dict):
        return [payload], False
    raise TypeError(f"Unsupported JSON container in {path}.")


def write_records(path: Path, records: Sequence[Dict[str, Any]], as_jsonl: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if as_jsonl:
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return
    path.write_text(json.dumps(list(records), ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_path_key(raw_path: str) -> str:
    return raw_path.replace("\\", "/").strip().lower()


def basename_key(raw_path: str) -> str:
    normalized = normalize_path_key(raw_path)
    return normalized.rsplit("/", 1)[-1]


def first_present(record: Dict[str, Any], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        value = record.get(key)
        if value:
            return str(value)
    return None


def extract_clip_payload(record: Dict[str, Any]) -> Any:
    if "cosine_similarity" in record:
        return record["cosine_similarity"]
    return record


def build_clip_index(records: Sequence[Dict[str, Any]], key_candidates: Sequence[str]) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    basename_index: Dict[str, Any] = {}
    fullpath_index: Dict[str, Any] = {}
    duplicate_basenames = 0

    for record in records:
        raw_path = first_present(record, key_candidates)
        if not raw_path:
            continue
        payload = extract_clip_payload(record)
        base_key = basename_key(raw_path)
        full_key = normalize_path_key(raw_path)

        if base_key in basename_index:
            duplicate_basenames += 1
        else:
            basename_index[base_key] = payload
        fullpath_index[full_key] = payload

    return basename_index, fullpath_index, duplicate_basenames


def merge_records(
    pair_records: Sequence[Dict[str, Any]],
    clip_basename_index: Dict[str, Any],
    clip_fullpath_index: Dict[str, Any],
    pair_key_candidates: Sequence[str],
    output_field: str,
    allow_missing: bool,
) -> Tuple[List[Dict[str, Any]], int, int]:
    merged: List[Dict[str, Any]] = []
    matched = 0
    missing = 0

    for record in pair_records:
        raw_path = first_present(record, pair_key_candidates)
        payload = None

        if raw_path:
            payload = clip_basename_index.get(basename_key(raw_path))
            if payload is None:
                payload = clip_fullpath_index.get(normalize_path_key(raw_path))

        if payload is None:
            missing += 1
            if not allow_missing:
                raise KeyError(f"Could not find CLIP scores for pair record path: {raw_path!r}")
            merged_record = dict(record)
        else:
            matched += 1
            merged_record = dict(record)
            merged_record[output_field] = payload

        merged.append(merged_record)

    return merged, matched, missing


def main() -> None:
    args = build_parser().parse_args()

    pair_records, pair_is_jsonl = load_records(args.pairs_jsonl)
    clip_records, _ = load_records(args.clip_json)

    clip_basename_index, clip_fullpath_index, duplicate_basenames = build_clip_index(
        clip_records,
        args.clip_key_candidates,
    )

    merged_records, matched, missing = merge_records(
        pair_records=pair_records,
        clip_basename_index=clip_basename_index,
        clip_fullpath_index=clip_fullpath_index,
        pair_key_candidates=args.image_key_candidates,
        output_field=args.output_field,
        allow_missing=args.allow_missing,
    )

    write_records(args.output_jsonl, merged_records, as_jsonl=pair_is_jsonl)

    summary = {
        "pairs_jsonl": str(args.pairs_jsonl),
        "clip_json": str(args.clip_json),
        "output_jsonl": str(args.output_jsonl),
        "output_field": args.output_field,
        "pair_records": len(pair_records),
        "clip_records": len(clip_records),
        "matched_records": matched,
        "missing_records": missing,
        "duplicate_clip_basenames": duplicate_basenames,
        "allow_missing": bool(args.allow_missing),
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
