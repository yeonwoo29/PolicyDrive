import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.behavior_labeling.config import load_config
from tools.behavior_labeling.dataset import NuScenesBehaviorDataset
from tools.behavior_labeling.io_utils import dump_json, setup_logger, write_text
from tools.behavior_labeling.paths import PathResolver
from tools.behavior_labeling.reporting import markdown_table


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect nuScenes behavior-label schema and wiring.")
    parser.add_argument(
        "--config",
        default="configs/behavior_labeling_nuscenes.py",
        help="Path to config file.",
    )
    return parser.parse_args()


def array_summary(value):
    if isinstance(value, np.ndarray):
        return f"ndarray[{value.dtype}] shape={tuple(value.shape)}"
    if isinstance(value, dict):
        return f"dict keys={list(value.keys())[:8]}"
    if isinstance(value, list):
        first_type = type(value[0]).__name__ if value else "None"
        return f"list len={len(value)} first={first_type}"
    return f"{type(value).__name__}"


def main():
    args = parse_args()
    config = load_config(args.config)
    resolver = PathResolver(config)
    dataset = NuScenesBehaviorDataset(config, resolver)
    log_path = resolver.resolve_output_subdir("logs") / "inspect_nuscenes_behavior_schema.log"
    logger = setup_logger(log_path, name="inspect_nuscenes_behavior_schema")
    logger.info("Resolved dataset root: %s", resolver.dataset_root)
    logger.info("Resolved output root: %s", resolver.output_root)

    split_sections = []
    summary_payload = {
        "paths": [],
        "splits": {},
        "map_schema": {},
        "coarse_command": {},
    }

    for split in ["train", "val", "test"]:
        bundle = dataset.load_split(split)
        example = bundle.infos[0]
        key_rows = []
        availability_rows = []
        field_counter = Counter()
        for info in bundle.infos:
            for key in info.keys():
                field_counter[key] += 1
        for key in sorted(example.keys()):
            key_rows.append((key, array_summary(example[key])))
            availability_rows.append((key, field_counter[key], f"{field_counter[key] / len(bundle.infos):.3f}"))
        if split != "test":
            coarse_counter = Counter(
                int(np.argmax(np.asarray(info["gt_ego_fut_cmd"]))) for info in bundle.infos
            )
            zero_ego_status = int(
                sum(np.all(np.isclose(np.asarray(info["ego_status"], dtype=np.float32), 0.0)) for info in bundle.infos)
            )
        else:
            coarse_counter = Counter()
            zero_ego_status = None
        summary_payload["splits"][split] = {
            "num_infos": len(bundle.infos),
            "num_scenes": len({info["scene_token"] for info in bundle.infos}),
            "example_keys": sorted(example.keys()),
            "coarse_counter": dict(coarse_counter),
            "zero_ego_status": zero_ego_status,
        }
        split_sections.append(
            "\n".join(
                [
                    f"## Split `{split}`",
                    "",
                    f"- info pkl: `{bundle.info_path}`",
                    f"- version: `{bundle.version}`",
                    f"- samples: `{len(bundle.infos)}`",
                    f"- scenes: `{len({info['scene_token'] for info in bundle.infos})}`",
                    f"- zero-filled ego_status rows: `{zero_ego_status}`" if zero_ego_status is not None else "- zero-filled ego_status rows: unavailable",
                    "",
                    "Representative key schema:",
                    markdown_table(["key", "summary"], key_rows),
                    "",
                    "Availability audit:",
                    markdown_table(["key", "count", "ratio"], availability_rows),
                    "",
                ]
            )
        )

    map_path = resolver.dataset_root / "maps" / "expansion" / "singapore-onenorth.json"
    with map_path.open("r", encoding="utf-8") as f:
        map_payload = json.load(f)
    map_rows = []
    for key in [
        "lane",
        "lane_connector",
        "connectivity",
        "road_segment",
        "road_block",
        "stop_line",
        "ped_crossing",
        "traffic_light",
        "arcline_path_3",
    ]:
        value = map_payload.get(key)
        if isinstance(value, list) and value:
            map_rows.append((key, len(value), ", ".join(sorted(value[0].keys()))))
        elif isinstance(value, dict):
            sample_key = next(iter(value.keys())) if value else ""
            sample_value = value[sample_key] if sample_key else {}
            map_rows.append((key, len(value), f"dict sample={sample_value}"))
        else:
            map_rows.append((key, 0, type(value).__name__))
    summary_payload["map_schema"] = {
        "top_level_keys": sorted(map_payload.keys()),
        "selected_layers": map_rows,
    }

    path_rows = resolver.as_report_rows()
    summary_payload["paths"] = path_rows

    coarse_train = summary_payload["splits"]["train"]["coarse_counter"]
    coarse_val = summary_payload["splits"]["val"]["coarse_counter"]
    summary_payload["coarse_command"] = {
        "generation_file": "tools/data_converter/nuscenes_converter.py",
        "generation_rule": [
            "final future x >= 2 -> [1, 0, 0] turn_right",
            "final future x <= -2 -> [0, 1, 0] turn_left",
            "otherwise -> [0, 0, 1] go_straight",
        ],
        "class_order": ["turn_right", "turn_left", "go_straight"],
        "train_counter": coarse_train,
        "val_counter": coarse_val,
        "usage_files": [
            "projects/mmdet3d_plugin/models/motion/decoder.py",
            "projects/mmdet3d_plugin/models/motion/target.py",
            "projects/mmdet3d_plugin/datasets/evaluation/planning/planning_eval.py",
            "tools/visualization/bev_render.py",
        ],
    }

    report = "\n".join(
        [
            "# RECON Report",
            "",
            "## Path Resolution",
            markdown_table(["label", "selected", "status"], path_rows),
            "",
            "## Repo Wiring",
            "- Converter / info generation: `tools/data_converter/nuscenes_converter.py`",
            "- Dataset loader: `projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py`",
            "- Map extractor: `projects/mmdet3d_plugin/datasets/map_utils/nuscmap_extractor.py`",
            "- Existing visualization: `tools/visualization/bev_render.py`, `tools/visualization/cam_render.py`",
            "- Configs using planning keys: `projects/configs/planning_configs/planning_small_stage2.py`",
            "",
            "## Coarse Command Trace",
            "- Generation file: `tools/data_converter/nuscenes_converter.py`",
            "- Stored field: `gt_ego_fut_cmd`",
            "- Class order: `turn_right`, `turn_left`, `go_straight`",
            "- Rule: final future lidar-frame x offset thresholded at +/-2 meters before differencing",
            "- Known limitation: topology-unaware heuristic based only on final lateral displacement",
            "",
            "Train coarse-command counts:",
            markdown_table(["class_index", "count"], list(sorted(coarse_train.items()))),
            "",
            "Val coarse-command counts:",
            markdown_table(["class_index", "count"], list(sorted(coarse_val.items()))),
            "",
            "## Raw Map Schema",
            markdown_table(["layer", "count", "sample_fields"], map_rows),
            "",
            "Unavailable for labeling:",
            "- Dynamic traffic-light state is not present in the raw dataset wiring inspected here.",
            "- Repo info PKLs do not serialize lane tokens, lane connectors, connectivity, or stop-line associations; the labeler must reopen raw map tables.",
            "",
            "## Split Schema Audit",
            *split_sections,
            "",
            "## Key Mismatches",
            "- `data/nuscenes` in the repo is not a reliable live dataset directory in this checkout; embedded `./data/nuscenes/...` paths require remapping.",
            "- `test` info PKL lacks `ego_status`, GT boxes, GT futures, and `gt_ego_fut_cmd`; test remains audit-only.",
            "- `map_annos` contains only vectorized `ped_crossing`, `divider`, `boundary`, which is insufficient for turn vs lane-change topology reasoning.",
            "- `ego_status` can be silently zero-filled by the converter; train split has known zero-filled rows.",
            "",
            "## Labeling Design Implications",
            "- PATH must combine geometry with raw map topology queries.",
            "- SPEED can use `ego_status` when valid and fall back to future-step differencing when it is zero-filled or missing.",
            "- CAUSE must remain conservative and audit-heavy because lead/conflict evidence is heuristic.",
        ]
    )

    report_path = resolver.resolve_output_subdir("reports") / config["reports"]["recon_report"]
    write_text(report_path, report)
    dump_json(resolver.resolve_output_subdir("stats") / "schema_audit.json", summary_payload)
    logger.info("Wrote recon report to %s", report_path)


if __name__ == "__main__":
    main()
