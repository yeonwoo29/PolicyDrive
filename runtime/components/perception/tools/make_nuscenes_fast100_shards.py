#!/usr/bin/env python3
"""Create small train shards and validation subset PKLs for fast Perception runs."""

from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pkl", type=Path, required=True)
    parser.add_argument("--val-pkl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=100)
    parser.add_argument("--train-max-samples", type=int, default=100)
    parser.add_argument("--val-max-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def load_payload(path: Path) -> tuple[Any, list[dict]]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    infos = payload["infos"] if isinstance(payload, dict) and "infos" in payload else payload
    return payload, list(infos)


def save_payload(template: Any, infos: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(template, dict) and "infos" in template:
        payload = dict(template)
        payload["infos"] = infos
    else:
        payload = infos
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def split_evenly(items: list[dict], parts: int) -> list[list[dict]]:
    return [items[index::parts] for index in range(parts)]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    train_template, train_infos = load_payload(args.train_pkl)
    val_template, val_infos = load_payload(args.val_pkl)
    rng.shuffle(train_infos)
    rng.shuffle(val_infos)
    train_subset = train_infos[: args.train_max_samples]
    val_subset = val_infos[: args.val_max_samples]

    shard_dir = args.output_dir / "train_shards"
    shard_paths = []
    for shard_index, shard_infos in enumerate(split_evenly(train_subset, args.num_shards)):
        shard_path = shard_dir / f"train_shard_{shard_index:03d}.pkl"
        save_payload(train_template, shard_infos, shard_path)
        shard_paths.append(shard_path)

    val_path = args.output_dir / f"val_subset_{len(val_subset)}.pkl"
    save_payload(val_template, val_subset, val_path)

    manifest = {
        "train_pkl": str(args.train_pkl),
        "val_pkl": str(args.val_pkl),
        "num_shards": args.num_shards,
        "train_max_samples": args.train_max_samples,
        "val_max_samples": args.val_max_samples,
        "train_subset_count": len(train_subset),
        "val_subset_count": len(val_subset),
        "val_subset_pkl": str(val_path),
        "shards": [{"index": i, "path": str(path), "samples": len(split_evenly(train_subset, args.num_shards)[i])} for i, path in enumerate(shard_paths)],
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
