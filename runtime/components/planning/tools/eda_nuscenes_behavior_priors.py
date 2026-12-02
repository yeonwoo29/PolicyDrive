import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.behavior_labeling.config import load_config
from tools.behavior_labeling.dataset import NuScenesBehaviorDataset
from tools.behavior_labeling.features import compute_ego_motion_features
from tools.behavior_labeling.io_utils import dump_csv, dump_json, dump_jsonl, setup_logger, write_text
from tools.behavior_labeling.map_reasoning import MapContextBuilder
from tools.behavior_labeling.paths import PathResolver
from tools.behavior_labeling.pipeline import extract_behavior_features, select_stratified_indices
from tools.behavior_labeling.reporting import markdown_table
from tools.behavior_labeling.rules import classify_behavior_record


def parse_args():
    parser = argparse.ArgumentParser(description="Targeted EDA for nuScenes ego-behavior labeling.")
    parser.add_argument(
        "--config",
        default="configs/behavior_labeling_nuscenes.py",
        help="Path to config file.",
    )
    return parser.parse_args()


def save_hist(values, bins, path: Path, title: str, xlabel: str, sample_note: str):
    values = np.asarray(values, dtype=np.float32)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(values, bins=bins, color="#4c78a8", alpha=0.9)
    ax.set_title(f"{title}\n{sample_note}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_bar(items, counts, path: Path, title: str, ylabel: str, sample_note: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(items, counts, color="#72b7b2")
    ax.set_title(f"{title}\n{sample_note}")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.15, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_scatter(x, y, labels, path: Path, title: str, xlabel: str, ylabel: str, sample_note: str):
    colors = {
        "turn": "#d62728",
        "lane_change": "#1f77b4",
        "other": "#888888",
    }
    fig, ax = plt.subplots(figsize=(6, 6))
    for label in sorted(set(labels)):
        mask = np.array([lab == label for lab in labels])
        ax.scatter(np.asarray(x)[mask], np.asarray(y)[mask], s=10, alpha=0.6, label=label, color=colors.get(label, "#444444"))
    ax.set_title(f"{title}\n{sample_note}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def quantile_summary(values, qs=(5, 25, 50, 75, 95)):
    values = np.asarray(values, dtype=np.float32)
    if len(values) == 0:
        return {}
    return {f"p{q}": float(np.percentile(values, q)) for q in qs}


def coarse_name(idx: int) -> str:
    return ["turn_right", "turn_left", "go_straight"][idx]


def main():
    args = parse_args()
    config = load_config(args.config)
    resolver = PathResolver(config)
    dataset = NuScenesBehaviorDataset(config, resolver)
    map_builder = MapContextBuilder(str(resolver.dataset_root), config)
    log_path = resolver.resolve_output_subdir("logs") / "eda_nuscenes_behavior_priors.log"
    logger = setup_logger(log_path, name="eda_nuscenes_behavior_priors")

    fig_dir = resolver.resolve_output_subdir("figures") / "eda"
    stats_dir = resolver.resolve_output_subdir("stats") / "eda"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    availability_summary = {}
    motion_rows = []
    topology_rows = []
    prelabel_rows = []

    for split in ["train", "val"]:
        bundle = dataset.load_split(split)
        topology_subset = set(
            select_stratified_indices(
                bundle,
                config["eda"]["topology_sample_limit_per_split"],
                config["seed"] + (0 if split == "train" else 1),
            )
        )
        interaction_subset = set(
            select_stratified_indices(
                bundle,
                config["eda"]["interaction_sample_limit_per_split"],
                config["seed"] + 10 + (0 if split == "train" else 1),
            )
        )
        full_subset = topology_subset.union(interaction_subset)

        key_counter = Counter()
        mask_lengths = []
        for info in bundle.infos:
            for key in info.keys():
                key_counter[key] += 1
            if "gt_ego_fut_masks" in info:
                mask_lengths.append(int(np.sum(np.asarray(info["gt_ego_fut_masks"]) > 0.5)))
        availability_summary[split] = {
            "num_samples": len(bundle.infos),
            "num_scenes": len({info["scene_token"] for info in bundle.infos}),
            "fields": dict(key_counter),
            "ego_mask_length_summary": quantile_summary(mask_lengths),
        }

        for idx, info in enumerate(bundle.infos):
            dt_list = dataset.get_future_time_deltas(bundle.version, info["token"], len(info.get("gt_ego_fut_trajs", [])))
            motion = compute_ego_motion_features(info, dt_list, config)
            motion_rows.append(
                {
                    "split": split,
                    "sample_token": info["token"],
                    "scene_token": info["scene_token"],
                    "map_location": info["map_location"],
                    "coarse_command_idx": motion["coarse_command_idx"],
                    "coarse_command_name": motion["coarse_command_name"],
                    "speed_now": motion["speed_now"],
                    "future_mean_speed": motion["future_mean_speed"],
                    "future_end_speed": motion["future_end_speed"],
                    "total_displacement": motion["total_displacement"],
                    "short_displacement": motion["short_displacement"],
                    "heading_delta": motion["heading_delta"],
                    "signed_heading_delta": motion["signed_heading_delta"],
                    "lateral_shift": motion["lateral_shift"],
                    "longitudinal_progress": motion["longitudinal_progress"],
                    "near_zero_motion_duration": motion["near_zero_motion_duration"],
                    "restart_after_stop": motion["restart_after_stop"],
                    "valid_steps": motion["valid_steps"],
                    "speed_source": motion["speed_source"],
                    "zero_ego_status": motion["zero_ego_status"],
                }
            )
            if idx not in full_subset:
                continue
            features = extract_behavior_features(info, bundle.version, dataset, map_builder, config)
            classified = classify_behavior_record(features, config)
            row = {
                "split": split,
                "sample_token": info["token"],
                "coarse_command_name": features["coarse_command_name"],
                "signed_heading_delta": features["signed_heading_delta"],
                "lateral_shift": features["lateral_shift"],
                "longitudinal_progress": features["longitudinal_progress"],
                "intersection_flag": features["lane_context"]["intersection_flag"],
                "has_lane_transition": features["lane_context"]["has_lane_transition"],
                "lane_connector_traversal": bool(features["lane_context"]["lane_connector_tokens"]),
                "map_available": features["lane_context"]["map_available"],
                "lead_candidate": features["lead_candidate"]["flag"],
                "lead_distance": features["lead_candidate"].get("distance"),
                "crossing_conflict_candidate": features["crossing_conflict_candidate"]["flag"],
                "merge_conflict_candidate": features["merge_conflict_candidate"]["flag"],
                "stopline_distance_m": features["stopline_distance_m"],
                "ped_crossing_distance_m": features["ped_crossing_distance_m"],
                "path_label": classified["path_label"],
                "speed_label": classified["speed_label"],
                "cause_label": classified["cause_label"],
                "final_behavior": classified["final_behavior"],
                "low_confidence_flag": classified["low_confidence_flag"],
                "num_cause_candidates": len(classified["raw_cause_candidates"]),
            }
            topology_rows.append(row)
            prelabel_rows.append(row)

        logger.info("Collected motion rows for split=%s: %d", split, len([r for r in motion_rows if r["split"] == split]))
        logger.info("Collected topology rows for split=%s: %d", split, len([r for r in topology_rows if r["split"] == split]))

    dump_json(stats_dir / "availability_summary.json", availability_summary)
    dump_jsonl(stats_dir / "motion_rows.jsonl", motion_rows)
    dump_jsonl(stats_dir / "topology_rows.jsonl", topology_rows)

    bins = config["eda"]["bins"]
    sample_note_motion = f"train+val n={len(motion_rows)}"
    save_hist([row["speed_now"] for row in motion_rows], bins, fig_dir / "current_speed_hist.png", "Current Speed Distribution", "m/s", sample_note_motion)
    save_hist([row["future_mean_speed"] for row in motion_rows], bins, fig_dir / "future_mean_speed_hist.png", "Future Mean Speed Distribution", "m/s", sample_note_motion)
    save_hist([row["future_end_speed"] for row in motion_rows], bins, fig_dir / "future_end_speed_hist.png", "Future End Speed Distribution", "m/s", sample_note_motion)
    save_hist([row["total_displacement"] for row in motion_rows], bins, fig_dir / "total_displacement_hist.png", "Total Displacement Distribution", "m", sample_note_motion)
    save_hist([row["short_displacement"] for row in motion_rows], bins, fig_dir / "short_horizon_displacement_hist.png", "Short-Horizon Displacement Distribution", "m", sample_note_motion)
    save_hist([row["heading_delta"] for row in motion_rows], bins, fig_dir / "heading_delta_hist.png", "Heading Delta Distribution", "deg", sample_note_motion)
    save_hist([row["signed_heading_delta"] for row in motion_rows], bins, fig_dir / "signed_heading_delta_hist.png", "Signed Heading Delta Distribution", "deg", sample_note_motion)
    save_hist([row["lateral_shift"] for row in motion_rows], bins, fig_dir / "lateral_shift_hist.png", "Lateral Shift Distribution", "m", sample_note_motion)
    save_hist([row["longitudinal_progress"] for row in motion_rows], bins, fig_dir / "longitudinal_progress_hist.png", "Longitudinal Progress Distribution", "m", sample_note_motion)
    save_hist([row["near_zero_motion_duration"] for row in motion_rows], bins, fig_dir / "near_zero_motion_duration_hist.png", "Near-Zero Motion Duration", "s", sample_note_motion)

    restart_counts = Counter("restart_after_stop" if row["restart_after_stop"] else "no_restart_after_stop" for row in motion_rows)
    save_bar(list(restart_counts.keys()), list(restart_counts.values()), fig_dir / "restart_after_stop_summary.png", "Stop Then Restart Summary", "count", sample_note_motion)

    by_coarse = defaultdict(list)
    for row in motion_rows:
        by_coarse[row["coarse_command_name"]].append(row)
    for metric, filename, xlabel in [
        ("future_mean_speed", "coarse_command_speed_distribution.png", "future mean speed (m/s)"),
        ("signed_heading_delta", "coarse_command_heading_distribution.png", "signed heading delta (deg)"),
        ("lateral_shift", "coarse_command_lateral_shift_distribution.png", "lateral shift (m)"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = []
        series = []
        for coarse in ["turn_right", "turn_left", "go_straight"]:
            labels.append(coarse)
            series.append([row[metric] for row in by_coarse.get(coarse, [])])
        ax.boxplot(series, labels=labels, showfliers=False)
        ax.set_title(f"{metric} by coarse command\n{sample_note_motion}")
        ax.set_ylabel(xlabel)
        ax.grid(alpha=0.15)
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=180)
        plt.close(fig)

    rep_fig, rep_ax = plt.subplots(figsize=(6, 6))
    palette = {"turn_right": "#d62728", "turn_left": "#1f77b4", "go_straight": "#2ca02c"}
    rep_count = 0
    for row in motion_rows:
        if rep_count >= 60:
            break
        coarse = row["coarse_command_name"]
        if coarse not in palette:
            continue
        rep_ax.scatter(row["lateral_shift"], row["longitudinal_progress"], s=10, color=palette[coarse], alpha=0.5)
        rep_count += 1
    rep_ax.set_title(f"Representative Trajectory Endpoints by Coarse Command\nsubset n={rep_count}")
    rep_ax.set_xlabel("lateral shift (m)")
    rep_ax.set_ylabel("longitudinal progress (m)")
    rep_ax.grid(alpha=0.15)
    rep_fig.tight_layout()
    rep_fig.savefig(fig_dir / "coarse_command_representative_trajectory_endpoints.png", dpi=180)
    plt.close(rep_fig)

    sample_note_topology = f"subset n={len(topology_rows)}"
    intersection_counter = Counter("intersection" if row["intersection_flag"] else "non_intersection" for row in topology_rows)
    save_bar(list(intersection_counter.keys()), list(intersection_counter.values()), fig_dir / "intersection_ratio.png", "Intersection vs Non-Intersection", "count", sample_note_topology)
    connector_counter = Counter("connector" if row["lane_connector_traversal"] else "no_connector" for row in topology_rows)
    save_bar(list(connector_counter.keys()), list(connector_counter.values()), fig_dir / "lane_connector_traversal_frequency.png", "Lane Connector Traversal", "count", sample_note_topology)
    transition_counter = Counter("transition" if row["has_lane_transition"] else "no_transition" for row in topology_rows)
    save_bar(list(transition_counter.keys()), list(transition_counter.values()), fig_dir / "lane_transition_frequency.png", "Lane Transition Frequency", "count", sample_note_topology)

    scatter_labels = []
    scatter_x = []
    scatter_y = []
    for row in topology_rows:
        scatter_x.append(row["signed_heading_delta"])
        scatter_y.append(row["lateral_shift"])
        if row["path_label"].startswith("turn"):
            scatter_labels.append("turn")
        elif row["path_label"].startswith("lane_change"):
            scatter_labels.append("lane_change")
        else:
            scatter_labels.append("other")
    save_scatter(scatter_x, scatter_y, scatter_labels, fig_dir / "turn_vs_lane_change_heading_lateral_scatter.png", "Turn vs Lane Change Candidates", "signed heading delta (deg)", "lateral shift (m)", sample_note_topology)

    lead_distances = [row["lead_distance"] for row in topology_rows if row["lead_distance"] is not None]
    if lead_distances:
        save_hist(lead_distances, bins, fig_dir / "same_lane_lead_distance_hist.png", "Same-Lane Lead Distance", "m", sample_note_topology)
    save_bar(
        ["lead", "crossing_conflict", "merge_conflict", "stopline_candidate"],
        [
            sum(int(row["lead_candidate"]) for row in topology_rows),
            sum(int(row["crossing_conflict_candidate"]) for row in topology_rows),
            sum(int(row["merge_conflict_candidate"]) for row in topology_rows),
            sum(int(row["stopline_distance_m"] <= config["thresholds"]["cause"]["stopline_distance_m"]) for row in topology_rows),
        ],
        fig_dir / "cause_candidate_coverage_bar.png",
        "Cause Candidate Coverage",
        "count",
        sample_note_topology,
    )
    save_hist([row["stopline_distance_m"] for row in topology_rows], bins, fig_dir / "stopline_proximity_hist.png", "Stopline Proximity", "m", sample_note_topology)
    overlap_counter = Counter("ambiguous" if row["num_cause_candidates"] > 1 else "single_or_none" for row in topology_rows)
    save_bar(list(overlap_counter.keys()), list(overlap_counter.values()), fig_dir / "cause_overlap_bar.png", "Cause Ambiguity / Overlap", "count", sample_note_topology)

    for field, filename, title in [
        ("path_label", "path_class_count_bar.png", "PATH Candidate Distribution"),
        ("speed_label", "speed_class_count_bar.png", "SPEED Candidate Distribution"),
        ("cause_label", "cause_class_count_bar.png", "CAUSE Candidate Distribution"),
        ("final_behavior", "final_behavior_count_bar.png", "Final Behavior Candidate Distribution"),
    ]:
        counts = Counter(row[field] for row in prelabel_rows)
        save_bar(list(counts.keys()), list(counts.values()), fig_dir / filename, title, "count", sample_note_topology)

    low_conf_counter = Counter("low_confidence" if row["low_confidence_flag"] else "confident" for row in prelabel_rows)
    save_bar(list(low_conf_counter.keys()), list(low_conf_counter.values()), fig_dir / "low_confidence_ratio_bar.png", "Low-Confidence Candidate Ratio", "count", sample_note_topology)
    ambiguous_counter = Counter("ambiguous" if row["num_cause_candidates"] > 1 else "not_ambiguous" for row in prelabel_rows)
    save_bar(list(ambiguous_counter.keys()), list(ambiguous_counter.values()), fig_dir / "ambiguous_multitrigger_ratio_bar.png", "Ambiguous Multi-Trigger Ratio", "count", sample_note_topology)

    coarse_final_counts = defaultdict(Counter)
    for row in prelabel_rows:
        coarse_final_counts[row["coarse_command_name"]][row["final_behavior"]] += 1
    heatmap_rows = []
    for coarse, counter in coarse_final_counts.items():
        for final_behavior, count in sorted(counter.items()):
            heatmap_rows.append({"coarse_command_name": coarse, "final_behavior": final_behavior, "count": count})
    dump_csv(stats_dir / "coarse_command_conditioned_final_behavior.csv", heatmap_rows, ["coarse_command_name", "final_behavior", "count"])

    threshold_rows = []
    motion_np = {key: np.asarray([row[key] for row in motion_rows], dtype=np.float32) for key in [
        "speed_now", "future_mean_speed", "future_end_speed", "signed_heading_delta", "lateral_shift",
    ]}
    low_progress_mask = np.asarray([row["longitudinal_progress"] <= config["thresholds"]["speed"]["stop_progress_max_m"] for row in motion_rows], dtype=bool)
    stop_speed_summary = quantile_summary(motion_np["future_mean_speed"][low_progress_mask]) if low_progress_mask.any() else {}
    turn_like = np.asarray([abs(row["signed_heading_delta"]) for row in motion_rows if row["coarse_command_name"] in {"turn_left", "turn_right"}], dtype=np.float32)
    straight_like = np.asarray([abs(row["signed_heading_delta"]) for row in motion_rows if row["coarse_command_name"] == "go_straight"], dtype=np.float32)
    chosen = config["thresholds"]
    threshold_rows.extend(
        [
            {
                "rule_name": "stop rule",
                "candidate_feature": "future_mean_speed",
                "candidate_threshold": round(float(np.percentile(motion_np["future_mean_speed"], 10)), 3),
                "data_summary": str(stop_speed_summary),
                "chosen_threshold": chosen["speed"]["stop_speed_mps"],
                "reason": "conservative near-zero speed threshold supported by low-progress tail",
                "conservative_or_exploratory": "conservative",
                "expected_failure_mode": "brief rolling stops may become creep",
                "related_figure_path": str(fig_dir / "future_mean_speed_hist.png"),
            },
            {
                "rule_name": "creep rule",
                "candidate_feature": "future_mean_speed",
                "candidate_threshold": round(float(np.percentile(motion_np["future_mean_speed"], 25)), 3),
                "data_summary": str(quantile_summary(motion_np["future_mean_speed"])),
                "chosen_threshold": chosen["speed"]["creep_speed_mps"],
                "reason": "captures slow rolling motion above stop threshold",
                "conservative_or_exploratory": "conservative",
                "expected_failure_mode": "dense traffic slow-down may appear as creep",
                "related_figure_path": str(fig_dir / "future_mean_speed_hist.png"),
            },
            {
                "rule_name": "turn rule",
                "candidate_feature": "abs(signed_heading_delta)",
                "candidate_threshold": round(float((np.percentile(straight_like, 95) + np.percentile(turn_like, 25)) / 2), 3) if len(turn_like) and len(straight_like) else chosen["path"]["turn_heading_deg"],
                "data_summary": f"straight={quantile_summary(straight_like)}, turn={quantile_summary(turn_like)}",
                "chosen_threshold": chosen["path"]["turn_heading_deg"],
                "reason": "separator between straight and coarse turn distributions, then tightened with topology evidence",
                "conservative_or_exploratory": "conservative",
                "expected_failure_mode": "wide gentle turns may fall below threshold",
                "related_figure_path": str(fig_dir / "coarse_command_heading_distribution.png"),
            },
            {
                "rule_name": "lane-change rule",
                "candidate_feature": "abs(lateral_shift)",
                "candidate_threshold": round(float(np.percentile(np.abs(motion_np["lateral_shift"]), 75)), 3),
                "data_summary": str(quantile_summary(np.abs(motion_np["lateral_shift"]))),
                "chosen_threshold": chosen["path"]["lane_change_lateral_m"],
                "reason": "keeps lane-change labeling on substantial lateral movement plus lane transition evidence",
                "conservative_or_exploratory": "conservative",
                "expected_failure_mode": "small lane nudges may remain keep",
                "related_figure_path": str(fig_dir / "lateral_shift_hist.png"),
            },
            {
                "rule_name": "stopline rule",
                "candidate_feature": "stopline_distance_m",
                "candidate_threshold": round(float(np.percentile(np.asarray([row["stopline_distance_m"] for row in topology_rows], dtype=np.float32), 20)), 3) if topology_rows else chosen["cause"]["stopline_distance_m"],
                "data_summary": str(quantile_summary([row["stopline_distance_m"] for row in topology_rows])),
                "chosen_threshold": chosen["cause"]["stopline_distance_m"],
                "reason": "close-range stopline window with no stronger conflict evidence",
                "conservative_or_exploratory": "conservative",
                "expected_failure_mode": "stopline far from sampled path due to map association noise",
                "related_figure_path": str(fig_dir / "stopline_proximity_hist.png"),
            },
        ]
    )
    dump_json(stats_dir / "threshold_candidates.json", threshold_rows)
    dump_csv(
        stats_dir / "threshold_candidates.csv",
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

    summary_md = "\n".join(
        [
            "# EDA Summary",
            "",
            "## Availability Audit",
            markdown_table(
                ["split", "samples", "scenes", "ego_mask_summary"],
                [
                    (
                        split,
                        availability_summary[split]["num_samples"],
                        availability_summary[split]["num_scenes"],
                        availability_summary[split]["ego_mask_length_summary"],
                    )
                    for split in ["train", "val"]
                ],
            ),
            "",
            "## Motion Threshold Candidate Table",
            markdown_table(
                [
                    "rule_name",
                    "candidate_feature",
                    "candidate_threshold",
                    "chosen_threshold",
                    "reason",
                ],
                [
                    (
                        row["rule_name"],
                        row["candidate_feature"],
                        row["candidate_threshold"],
                        row["chosen_threshold"],
                        row["reason"],
                    )
                    for row in threshold_rows
                ],
            ),
            "",
            "## Notes",
            f"- Motion histograms use train+val full sample count `{len(motion_rows)}`.",
            f"- Map/topology and cause feasibility plots use stratified subset count `{len(topology_rows)}`.",
            "- Dynamic traffic-light state remains unavailable and is excluded from all thresholding.",
        ]
    )
    write_text(resolver.resolve_output_subdir("reports") / "EDA_SUMMARY.md", summary_md)
    logger.info("Saved EDA outputs to %s and %s", fig_dir, stats_dir)


if __name__ == "__main__":
    main()
