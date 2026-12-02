import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.behavior_labeling.config import load_config
from tools.behavior_labeling.dataset import NuScenesBehaviorDataset
from tools.behavior_labeling.features import agent_future_local_paths
from tools.behavior_labeling.io_utils import load_jsonl, setup_logger
from tools.behavior_labeling.map_reasoning import MapContextBuilder
from tools.behavior_labeling.paths import PathResolver
from tools.behavior_labeling.pipeline import extract_behavior_features
from tools.behavior_labeling.visualization import build_bev_panel, build_camera_montage, combine_panels


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize nuScenes behavior labels.")
    parser.add_argument("--config", default="configs/behavior_labeling_nuscenes.py", help="Path to config.")
    parser.add_argument("--mode", default="dry_run", choices=["dry_run", "full"], help="Which label directory to visualize.")
    return parser.parse_args()


def pick_top(records, key, limit, reverse=True):
    return sorted(records, key=key, reverse=reverse)[:limit]


def render_group(records, out_dir: Path, dataset, bundles, map_builder, config, logger):
    out_dir.mkdir(parents=True, exist_ok=True)
    for rank, record in enumerate(records):
        split = record["split"]
        bundle = bundles[split]
        info = bundle.infos[record["info_index"]]
        features = extract_behavior_features(info, bundle.version, dataset, map_builder, config)
        agent_paths = agent_future_local_paths(info)
        camera = build_camera_montage(info, dataset, text_scale=config["visualization"]["camera_text_scale"])
        bev = build_bev_panel(
            info,
            record,
            features,
            agent_paths,
            max_agent_boxes=config["visualization"]["max_agent_boxes"],
        )
        combined = combine_panels(camera, bev)
        filename = f"{rank:03d}_{split}_{record['sample_token']}.png"
        import cv2
        cv2.imwrite(str(out_dir / filename), combined)
        logger.info("Saved visualization %s", out_dir / filename)


def main():
    args = parse_args()
    config = load_config(args.config)
    resolver = PathResolver(config)
    dataset = NuScenesBehaviorDataset(config, resolver)
    map_builder = MapContextBuilder(str(resolver.dataset_root), config)
    log_path = resolver.resolve_output_subdir("logs") / f"visualize_nuscenes_behavior_labels_{args.mode}.log"
    logger = setup_logger(log_path, name=f"visualize_nuscenes_behavior_labels_{args.mode}")

    bundles = {split: dataset.load_split(split) for split in ["train", "val"]}
    rows = []
    for split in ["train", "val"]:
        labels_path = resolver.resolve_output_subdir("labels") / args.mode / split / "behavior_labels.jsonl"
        if labels_path.exists():
            rows.extend(load_jsonl(labels_path))
    if not rows:
        raise FileNotFoundError("No labels found to visualize.")

    viz_root = resolver.resolve_output_subdir("viz")
    by_class_root = viz_root / "by_class"
    by_rule_root = viz_root / "by_rule"
    conflicts_root = viz_root / "conflicts"
    low_conf_root = viz_root / "low_confidence"

    examples_per_class = config["visualization"]["examples_per_class"]
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["behavior_9"]].append(row)
    for behavior, records in by_class.items():
        render_group(
            pick_top(records, key=lambda row: row["confidence_score"], limit=examples_per_class),
            by_class_root / behavior,
            dataset,
            bundles,
            map_builder,
            config,
            logger,
        )

    render_group(
        pick_top([row for row in rows if row["behavior_9"] == "stop"], key=lambda row: row["confidence_score"], limit=config["visualization"]["rule_examples_per_bucket"]),
        by_rule_root / "stop",
        dataset,
        bundles,
        map_builder,
        config,
        logger,
    )
    render_group(
        pick_top([row for row in rows if row["behavior_9"] == "stop_creep"], key=lambda row: row["confidence_score"], limit=config["visualization"]["rule_examples_per_bucket"]),
        by_rule_root / "creep",
        dataset,
        bundles,
        map_builder,
        config,
        logger,
    )
    render_group(
        pick_top(
            [row for row in rows if row["path_label"] in {"turn_left", "turn_right", "lane_change_left", "lane_change_right"}],
            key=lambda row: (row["path_label"], row["confidence_score"]),
            limit=config["visualization"]["rule_examples_per_bucket"],
        ),
        by_rule_root / "turn_vs_lane_change",
        dataset,
        bundles,
        map_builder,
        config,
        logger,
    )
    render_group(
        pick_top([row for row in rows if row["cause_label"] == "lead"], key=lambda row: row["confidence_score"], limit=config["visualization"]["rule_examples_per_bucket"]),
        by_rule_root / "lead",
        dataset,
        bundles,
        map_builder,
        config,
        logger,
    )
    render_group(
        pick_top([row for row in rows if row["cause_label"] == "stopline_rule"], key=lambda row: row["confidence_score"], limit=config["visualization"]["rule_examples_per_bucket"]),
        by_rule_root / "stopline_rule",
        dataset,
        bundles,
        map_builder,
        config,
        logger,
    )

    conflict_rows = [
        row
        for row in rows
        if len(row["raw_cause_candidates"]) > 1
        or (
            row["coarse_command_name"] == "go_straight"
            and row["behavior_9"] in {"turn_left", "turn_right"}
        )
    ]
    render_group(
        pick_top(conflict_rows, key=lambda row: 1.0 - row["confidence_score"], limit=config["visualization"]["rule_examples_per_bucket"]),
        conflicts_root,
        dataset,
        bundles,
        map_builder,
        config,
        logger,
    )
    render_group(
        pick_top([row for row in rows if row["low_confidence_flag"]], key=lambda row: 1.0 - row["confidence_score"], limit=config["visualization"]["rule_examples_per_bucket"]),
        low_conf_root,
        dataset,
        bundles,
        map_builder,
        config,
        logger,
    )


if __name__ == "__main__":
    main()
