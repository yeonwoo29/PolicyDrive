import argparse
import time
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.behavior_labeling.config import load_config
from tools.behavior_labeling.dataset import NuScenesBehaviorDataset
from tools.behavior_labeling.io_utils import dump_csv, dump_json, dump_jsonl, load_jsonl, setup_logger
from tools.behavior_labeling.map_reasoning import MapContextBuilder
from tools.behavior_labeling.paths import PathResolver
from tools.behavior_labeling.pipeline import build_label_record, select_dry_run_indices


def parse_args():
    parser = argparse.ArgumentParser(description="Build offline nuScenes ego-behavior labels.")
    parser.add_argument("--config", default="configs/behavior_labeling_nuscenes.py", help="Path to config.")
    parser.add_argument("--dry-run", action="store_true", help="Use stratified dry-run subset.")
    parser.add_argument("--splits", nargs="*", default=["train", "val"], help="Splits to process.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing jsonl if present.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    resolver = PathResolver(config)
    dataset = NuScenesBehaviorDataset(config, resolver)
    map_builder = MapContextBuilder(str(resolver.dataset_root), config)
    mode = "dry_run" if args.dry_run else "full"
    log_path = resolver.resolve_output_subdir("logs") / f"build_nuscenes_behavior_labels_{mode}.log"
    logger = setup_logger(log_path, name=f"build_nuscenes_behavior_labels_{mode}")

    label_root = resolver.resolve_output_subdir("labels") / mode
    label_root.mkdir(parents=True, exist_ok=True)
    cache_root = resolver.resolve_output_subdir("cache") / mode
    cache_root.mkdir(parents=True, exist_ok=True)

    processing_summary = {}
    for split in args.splits:
        if config["split_policy"].get(split) != "label":
            logger.info("Skipping split=%s due to policy=%s", split, config["split_policy"].get(split))
            continue
        bundle = dataset.load_split(split)
        split_root = label_root / split
        split_root.mkdir(parents=True, exist_ok=True)
        labels_path = split_root / "behavior_labels.jsonl"
        manifest_path = split_root / "manifest.csv"
        summary_path = split_root / "summary.json"
        fail_path = split_root / "failed_samples.json"
        cache_path = cache_root / f"{split}_feature_cache.jsonl"

        existing_rows = []
        processed_tokens = set()
        if args.resume and labels_path.exists():
            existing_rows = load_jsonl(labels_path)
            processed_tokens = {row["sample_token"] for row in existing_rows}
            logger.info("Resuming split=%s with %d existing rows", split, len(existing_rows))

        if args.dry_run:
            indices = select_dry_run_indices(bundle, config)
        else:
            indices = list(range(len(bundle.infos)))
        logger.info("Processing split=%s mode=%s count=%d", split, mode, len(indices))

        start = time.time()
        new_rows = []
        cache_rows = []
        failed = []
        for info_index in indices:
            info = bundle.infos[info_index]
            if info["token"] in processed_tokens:
                continue
            try:
                record, features = build_label_record(
                    info,
                    info_index,
                    split,
                    bundle.version,
                    dataset,
                    map_builder,
                    config,
                )
                new_rows.append(record)
                cache_rows.append(
                    {
                        "sample_token": record["sample_token"],
                        "split": split,
                        "info_index": info_index,
                        "valid_ego_steps": record["valid_ego_steps"],
                        "speed_source": record["speed_source"],
                        "map_available": record["map_available"],
                        "coarse_command_name": record["coarse_command_name"],
                        "path_label": record["path_label"],
                        "speed_label": record["speed_label"],
                        "cause_label": record["cause_label"],
                        "behavior_9": record["behavior_9"],
                        "same_lane_lead_found": record["same_lane_lead_found"],
                        "crossing_conflict_flag": record["crossing_conflict_flag"],
                        "merge_conflict_flag": record["merge_conflict_flag"],
                        "stopline_proximity_flag": record["stopline_proximity_flag"],
                    }
                )
            except Exception as exc:
                failed.append({"sample_token": info["token"], "info_index": info_index, "error": repr(exc)})
                logger.exception("Failed split=%s idx=%d token=%s", split, info_index, info["token"])

        all_rows = sorted(existing_rows + new_rows, key=lambda row: row["info_index"])
        dump_jsonl(labels_path, all_rows)
        dump_jsonl(cache_path, cache_rows)
        dump_csv(
            manifest_path,
            [
                {
                    "sample_token": row["sample_token"],
                    "scene_token": row["scene_token"],
                    "scene_name": row["scene_name"],
                    "timestamp": row["timestamp"],
                    "split": row["split"],
                    "info_index": row["info_index"],
                    "coarse_command_name": row["coarse_command_name"],
                    "behavior_9": row["behavior_9"],
                    "low_confidence_flag": row["low_confidence_flag"],
                }
                for row in all_rows
            ],
            [
                "sample_token",
                "scene_token",
                "scene_name",
                "timestamp",
                "split",
                "info_index",
                "coarse_command_name",
                "behavior_9",
                "low_confidence_flag",
            ],
        )
        dump_json(fail_path, failed)
        elapsed = time.time() - start
        summary = {
            "split": split,
            "mode": mode,
            "num_selected": len(indices),
            "num_written": len(all_rows),
            "num_new_rows": len(new_rows),
            "num_failed": len(failed),
            "elapsed_sec": elapsed,
            "samples_per_sec": len(new_rows) / max(elapsed, 1e-6),
            "labels_path": str(labels_path),
            "manifest_path": str(manifest_path),
            "fail_path": str(fail_path),
        }
        dump_json(summary_path, summary)
        processing_summary[split] = summary
        logger.info("Finished split=%s summary=%s", split, summary)

    audit_payload = {
        "policy": config["split_policy"]["test"],
        "reason": "repo test info PKL lacks GT futures and ego_status required for stable final behavior labels",
        "test_info_path": str(resolver.resolve_info_path("test")),
    }
    dump_json(resolver.resolve_output_subdir("reports") / f"TEST_AUDIT_{mode}.json", audit_payload)
    dump_json(label_root / "processing_summary.json", processing_summary)


if __name__ == "__main__":
    main()
