import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.behavior_labeling.config import load_config
from tools.behavior_labeling.io_utils import dump_csv, dump_json, load_jsonl, setup_logger, write_text
from tools.behavior_labeling.paths import PathResolver
from tools.behavior_labeling.reporting import (
    leakage_audit_rows,
    markdown_table,
    render_leakage_audit_md,
    render_threshold_summary_md,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze nuScenes behavior labels.")
    parser.add_argument("--config", default="configs/behavior_labeling_nuscenes.py", help="Path to config.")
    parser.add_argument("--mode", default="dry_run", choices=["dry_run", "full"], help="Label directory mode.")
    return parser.parse_args()


def save_bar(counter: Counter, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = list(counter.keys())
    values = list(counter.values())
    ax.bar(labels, values, color="#4c78a8")
    ax.set_title(title)
    ax.set_ylabel("count")
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_stacked_bars(rows, path: Path, title: str):
    coarse_names = ["turn_right", "turn_left", "go_straight"]
    behaviors = sorted({row["behavior_9"] for row in rows})
    series = {behavior: [] for behavior in behaviors}
    for coarse in coarse_names:
        subset = [row for row in rows if row["coarse_command_name"] == coarse]
        counter = Counter(row["behavior_9"] for row in subset)
        for behavior in behaviors:
            series[behavior].append(counter.get(behavior, 0))
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(coarse_names))
    for behavior in behaviors:
        values = np.array(series[behavior])
        ax.bar(coarse_names, values, bottom=bottom, label=behavior)
        bottom += values
    ax.set_title(title)
    ax.set_ylabel("count")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def load_json(path: Path):
    import json
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()
    config = load_config(args.config)
    resolver = PathResolver(config)
    log_path = resolver.resolve_output_subdir("logs") / f"analyze_nuscenes_behavior_labels_{args.mode}.log"
    logger = setup_logger(log_path, name=f"analyze_nuscenes_behavior_labels_{args.mode}")

    label_root = resolver.resolve_output_subdir("labels") / args.mode
    analysis_stats_dir = resolver.resolve_output_subdir("stats") / "label_analysis" / args.mode
    analysis_fig_dir = resolver.resolve_output_subdir("figures") / "label_analysis" / args.mode
    analysis_stats_dir.mkdir(parents=True, exist_ok=True)
    analysis_fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in ["train", "val"]:
        path = label_root / split / "behavior_labels.jsonl"
        if path.exists():
            rows.extend(load_jsonl(path))
    if not rows:
        raise FileNotFoundError(f"No label rows found under {label_root}")

    path_counter = Counter(row["path_label"] for row in rows)
    speed_counter = Counter(row["speed_label"] for row in rows)
    cause_counter = Counter(row["cause_label"] for row in rows)
    final_counter = Counter(row["behavior_9"] for row in rows)
    low_conf_counter = Counter("low_confidence" if row["low_confidence_flag"] else "confident" for row in rows)
    ambiguous_counter = Counter("ambiguous" if len(row["raw_cause_candidates"]) > 1 else "not_ambiguous" for row in rows)

    save_bar(path_counter, analysis_fig_dir / "path_class_count_bar.png", f"PATH Label Count ({args.mode})")
    save_bar(speed_counter, analysis_fig_dir / "speed_class_count_bar.png", f"SPEED Label Count ({args.mode})")
    save_bar(cause_counter, analysis_fig_dir / "cause_class_count_bar.png", f"CAUSE Label Count ({args.mode})")
    save_bar(final_counter, analysis_fig_dir / "final_behavior_count_bar.png", f"Final Behavior Count ({args.mode})")
    save_bar(low_conf_counter, analysis_fig_dir / "low_confidence_ratio_bar.png", f"Low-Confidence Ratio ({args.mode})")
    save_bar(ambiguous_counter, analysis_fig_dir / "ambiguous_multitrigger_ratio_bar.png", f"Ambiguous Multi-Trigger Ratio ({args.mode})")
    save_stacked_bars(rows, analysis_fig_dir / "coarse_conditioned_final_behavior_stacked.png", f"Coarse Command Conditioned Final Behavior ({args.mode})")

    scene_counter = Counter(row["scene_name"] for row in rows)
    mismatch_rows = []
    for row in rows:
        coarse = row["coarse_command_name"]
        final_behavior = row["behavior_9"]
        mismatch = False
        if coarse == "turn_right" and final_behavior not in {"turn_right", "yield", "stop", "stop_creep"}:
            mismatch = True
        elif coarse == "turn_left" and final_behavior not in {"turn_left", "yield", "stop", "stop_creep"}:
            mismatch = True
        elif coarse == "go_straight" and final_behavior in {"turn_left", "turn_right"}:
            mismatch = True
        if mismatch:
            mismatch_rows.append(
                {
                    "sample_token": row["sample_token"],
                    "scene_name": row["scene_name"],
                    "coarse_command_name": coarse,
                    "behavior_9": final_behavior,
                    "path_label": row["path_label"],
                    "speed_label": row["speed_label"],
                    "cause_label": row["cause_label"],
                    "confidence_score": row["confidence_score"],
                }
            )

    coarse_final_counts = defaultdict(Counter)
    for row in rows:
        coarse_final_counts[row["coarse_command_name"]][row["behavior_9"]] += 1
    coarse_final_table = []
    for coarse, counter in coarse_final_counts.items():
        for behavior, count in sorted(counter.items()):
            coarse_final_table.append({"coarse_command_name": coarse, "behavior_9": behavior, "count": count})

    dump_json(analysis_stats_dir / "summary.json", {
        "mode": args.mode,
        "num_rows": len(rows),
        "path_counter": dict(path_counter),
        "speed_counter": dict(speed_counter),
        "cause_counter": dict(cause_counter),
        "final_counter": dict(final_counter),
        "low_conf_counter": dict(low_conf_counter),
        "ambiguous_counter": dict(ambiguous_counter),
    })
    dump_csv(analysis_stats_dir / "coarse_conditioned_final_behavior.csv", coarse_final_table, ["coarse_command_name", "behavior_9", "count"])
    dump_csv(analysis_stats_dir / "scene_level_distribution.csv", [{"scene_name": scene, "count": count} for scene, count in scene_counter.most_common()], ["scene_name", "count"])
    dump_csv(analysis_stats_dir / "coarse_final_mismatches.csv", mismatch_rows, ["sample_token", "scene_name", "coarse_command_name", "behavior_9", "path_label", "speed_label", "cause_label", "confidence_score"])

    threshold_rows = load_json(resolver.resolve_output_subdir("stats") / "eda" / "threshold_candidates.json")
    threshold_csv_path = resolver.resolve_output_subdir("stats") / config["reports"]["threshold_summary_csv"]
    dump_csv(
        threshold_csv_path,
        threshold_rows,
        [
            "rule_name",
            "candidate_feature",
            "candidate_threshold",
            "data_summary",
            "chosen_threshold",
            "reason",
            "conservative_or_exploratory",
            "expected_failure_mode",
            "related_figure_path",
        ],
    )
    write_text(
        resolver.resolve_output_subdir("reports") / config["reports"]["threshold_summary_md"],
        render_threshold_summary_md(threshold_rows),
    )

    leakage_rows = leakage_audit_rows()
    write_text(
        resolver.resolve_output_subdir("reports") / config["reports"]["leakage_audit"],
        render_leakage_audit_md(leakage_rows),
    )

    rule_report = "\n".join(
        [
            "# Rule Decision Report",
            "",
            "## PATH Rules",
            "- `turn_left` / `turn_right`: signed heading threshold plus intersection or lane-connector evidence. See `figures/eda/coarse_command_heading_distribution.png` and `figures/eda/turn_vs_lane_change_heading_lateral_scatter.png`.",
            "- `lane_change_left` / `lane_change_right`: lateral shift plus lane-transition evidence outside intersection context.",
            "- `keep`: default when topology-aware turn/lane-change evidence is absent.",
            "",
            "## SPEED Rules",
            "- `stop`: sustained near-zero future speed with minimal progress.",
            "- `creep`: low-speed rolling motion above stop progress threshold.",
            "- `slow_down` / `speed_up`: current-to-future speed delta rules backed by `figures/eda/current_speed_hist.png` and `figures/eda/future_end_speed_hist.png`.",
            "",
            "## CAUSE Rules",
            "- `lead`: conservative same-lane lead heuristic using current position and map-lane consistency when available.",
            "- `crossing_conflict`: future-path conflict near intersections or crosswalks.",
            "- `merge_conflict`: target-side agent conflict during lane-change candidates.",
            "- `stopline_rule`: stop/creep near a stop line without stronger lead/conflict evidence.",
            "",
            "## Chosen Thresholds",
            markdown_table(
                ["rule_name", "chosen_threshold", "reason"],
                [(row["rule_name"], row["chosen_threshold"], row["reason"]) for row in threshold_rows],
            ),
            "",
            "## Expected Failure Modes",
            "- Stop vs creep remains ambiguous in dense queues and scene-tail truncations.",
            "- Wide gentle turns can under-shoot heading thresholds and fall back to keep or low-confidence.",
            "- Lead vs stopline_rule can overlap when a lead vehicle stops near the stop line.",
            "- Merge conflict coverage is intentionally conservative and may under-label sparse merge cases.",
            "",
            "## Qualitative Review Targets",
            "- `viz/by_rule/stop/`",
            "- `viz/by_rule/creep/`",
            "- `viz/by_rule/turn_vs_lane_change/`",
            "- `viz/by_rule/lead/`",
            "- `viz/by_rule/stopline_rule/`",
        ]
    )
    write_text(resolver.resolve_output_subdir("reports") / config["reports"]["rule_decision_report"], rule_report)

    exec_summary = "\n".join(
        [
            "# Executive Summary",
            "",
            f"- Mode analyzed: `{args.mode}`",
            f"- Labeled rows: `{len(rows)}`",
            f"- Final behavior top classes: `{final_counter.most_common(5)}`",
            f"- Low-confidence ratio: `{low_conf_counter['low_confidence'] / len(rows):.3f}`",
            f"- Ambiguous cause ratio: `{ambiguous_counter['ambiguous'] / len(rows):.3f}`",
            "- Most important signals: ego future geometry, current ego status, raw map topology, current agent state, oracle coarse command.",
            "- Dynamic traffic-light state remains unavailable and unused.",
            "- Recommended first review paths:",
            "  - `figures/eda/turn_vs_lane_change_heading_lateral_scatter.png`",
            "  - `figures/label_analysis/{}/coarse_conditioned_final_behavior_stacked.png`".format(args.mode),
            "  - `viz/by_rule/turn_vs_lane_change/`",
            "  - `viz/by_rule/lead/`",
            "  - `viz/conflicts/`",
        ]
    )
    write_text(resolver.resolve_output_subdir("reports") / config["reports"]["executive_summary"], exec_summary)

    master_report = "\n".join(
        [
            "# Behavior Labeling Report",
            "",
            "## Repo / Dataset Structure",
            "- Converter: `tools/data_converter/nuscenes_converter.py`",
            "- Dataset loader: `projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py`",
            "- Raw topology reopened from nuScenes map tables because serialized `map_annos` is geometry-only.",
            "",
            "## Coarse Command",
            "- Repo oracle `gt_ego_fut_cmd` is stored with every new label record.",
            "- It is generated from final future lateral displacement only and therefore tracked separately from the new behavior labels.",
            "",
            "## Final Label Summary",
            markdown_table(["label", "count"], final_counter.most_common()),
            "",
            "## Primitive Summary",
            markdown_table(["PATH", "count"], path_counter.most_common()),
            "",
            markdown_table(["SPEED", "count"], speed_counter.most_common()),
            "",
            markdown_table(["CAUSE", "count"], cause_counter.most_common()),
            "",
            "## Coarse / Final Mismatch",
            f"- mismatches saved to `{analysis_stats_dir / 'coarse_final_mismatches.csv'}`",
            f"- mismatch count: `{len(mismatch_rows)}`",
            "",
            "## Known Limitations",
            "- CAUSE labels are weak labels by design.",
            "- Test split remains audit-only.",
            "- Lane topology is inferred online from raw map API and can be unstable near sparse map coverage.",
            "",
            "## Leakage",
            f"- See `{resolver.resolve_output_subdir('reports') / config['reports']['leakage_audit']}`",
            "",
            "## Visualization",
            "- Class-wise examples: `viz/by_class/`",
            "- Rule-wise examples: `viz/by_rule/`",
            "- Conflict cases: `viz/conflicts/`",
            "- Low-confidence cases: `viz/low_confidence/`",
        ]
    )
    write_text(resolver.resolve_output_subdir("reports") / config["reports"]["master_report"], master_report)
    logger.info("Saved analysis outputs for mode=%s", args.mode)


if __name__ == "__main__":
    main()
