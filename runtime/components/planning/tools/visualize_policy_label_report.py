import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

W, L, H = 3, 4, 5
YAW = 6


def box3d_to_corners(box3d):
    corners_norm = np.stack(np.unravel_index(np.arange(8), [2] * 3), axis=1)
    corners_norm = corners_norm[[0, 1, 3, 2, 4, 5, 7, 6]]
    corners_norm = corners_norm - np.array([0.5, 0.5, 0.5], dtype=np.float32)
    corners = box3d[:, None, [W, L, H]] * corners_norm.reshape([1, 8, 3])

    rot_cos = np.cos(box3d[:, YAW])
    rot_sin = np.sin(box3d[:, YAW])
    rot_mat = np.tile(np.eye(3, dtype=np.float32)[None], (box3d.shape[0], 1, 1))
    rot_mat[:, 0, 0] = rot_cos
    rot_mat[:, 0, 1] = -rot_sin
    rot_mat[:, 1, 0] = rot_sin
    rot_mat[:, 1, 1] = rot_cos
    corners = (rot_mat[:, None] @ corners[..., None]).squeeze(axis=-1)
    corners += box3d[:, None, :3]
    return corners


MAP_COLORS = {
    0: "#cfcfcf",
    1: "#b8b8b8",
    2: "#8f8f8f",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize policy label statistics and BEV examples."
    )
    parser.add_argument(
        "--label-root",
        default="/workspace/v2/Planning-Nusc/nuScenes_policy_label",
        help="Root directory containing full/train and full/val behavior labels.",
    )
    parser.add_argument(
        "--train-info",
        default="data/infos/nuscenes_infos_train.pkl",
        help="Training info pickle path.",
    )
    parser.add_argument(
        "--val-info",
        default="data/infos/nuscenes_infos_val.pkl",
        help="Validation info pickle path.",
    )
    parser.add_argument(
        "--output-dir",
        default="vis_output/policy_label_report",
        help="Where to save charts and BEV panels.",
    )
    parser.add_argument(
        "--examples-per-label",
        type=int,
        default=1,
        help="How many top-confidence examples to save for each combined label.",
    )
    return parser.parse_args()


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def cumulative_traj(offsets: np.ndarray, valid_steps: int = None) -> np.ndarray:
    offsets = np.asarray(offsets, dtype=np.float32)
    if valid_steps is not None:
        offsets = offsets[:valid_steps]
    if offsets.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.cumsum(offsets, axis=0)


def valid_steps_from_mask(mask: np.ndarray) -> int:
    if mask is None:
        return 0
    return int(np.sum(np.asarray(mask) > 0.5))


def reconstruct_ego_path(info: dict) -> np.ndarray:
    valid = valid_steps_from_mask(info.get("gt_ego_fut_masks"))
    future = cumulative_traj(info.get("gt_ego_fut_trajs", np.zeros((0, 2))), valid)
    return np.concatenate([np.zeros((1, 2), dtype=np.float32), future], axis=0)


def reconstruct_agent_paths(info: dict, max_future_steps: int = None):
    boxes = np.asarray(info.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32)
    agent_offsets = np.asarray(
        info.get("gt_agent_fut_trajs", np.zeros((0, 0, 2))), dtype=np.float32
    )
    agent_masks = np.asarray(
        info.get("gt_agent_fut_masks", np.zeros((0, 0))), dtype=np.float32
    )
    names = [str(x) for x in info.get("gt_names", [])]
    paths = []
    for idx in range(len(boxes)):
        center = boxes[idx, :2]
        valid = valid_steps_from_mask(agent_masks[idx]) if idx < len(agent_masks) else 0
        if max_future_steps is not None:
            valid = min(valid, max_future_steps)
        traj = cumulative_traj(agent_offsets[idx], valid)
        path = np.concatenate([center[None, :], center[None, :] + traj], axis=0)
        paths.append(
            {
                "index": idx,
                "name": names[idx] if idx < len(names) else f"agent_{idx}",
                "path": path.astype(np.float32),
            }
        )
    return paths


def line_min_distance(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    diffs = a[:, None, :] - b[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    return float(dists.min())


def select_relevant_agents(record: dict, agent_paths, ego_path: np.ndarray, top_k: int = 3):
    scored = []
    for item in agent_paths:
        score = line_min_distance(ego_path, item["path"])
        front_bias = 0.0
        if len(item["path"]):
            front_bias = max(0.0, 10.0 - float(item["path"][0, 1])) * 0.05
        scored.append((score + front_bias, item))
    scored.sort(key=lambda x: x[0])
    return [item for _, item in scored[:top_k]]


def plot_counter(counter: Counter, title: str, path: Path, color: str):
    labels = list(counter.keys())
    values = list(counter.values())
    fig_h = max(4, 0.45 * len(labels) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.barh(labels, values, color=color)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("count")
    ax.grid(axis="x", alpha=0.18)
    for idx, value in enumerate(values):
        ax.text(value, idx, f" {value}", va="center", ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_stacked(rows, path: Path):
    coarse_names = ["turn_right", "turn_left", "go_straight"]
    modifiers = sorted(
        {
            row["fine_behavior_modifier"]
            for row in rows
            if row.get("fine_behavior_modifier") is not None
        }
    )
    series = {modifier: [] for modifier in modifiers}
    for coarse in coarse_names:
        subset = [row for row in rows if row["coarse_command_name"] == coarse]
        counter = Counter(row["fine_behavior_modifier"] for row in subset)
        for modifier in modifiers:
            series[modifier].append(counter.get(modifier, 0))
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(coarse_names))
    for modifier in modifiers:
        values = np.asarray(series[modifier], dtype=np.float32)
        ax.bar(coarse_names, values, bottom=bottom, label=modifier)
        bottom += values
    ax.set_title("Fine Behavior Modifier by Coarse Command")
    ax.set_ylabel("count")
    ax.grid(axis="y", alpha=0.15)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_agent_boxes(ax, info: dict, max_boxes: int = 32):
    boxes = np.asarray(info.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32)
    names = [str(name) for name in info.get("gt_names", [])]
    corners = box3d_to_corners(boxes) if len(boxes) else np.zeros((0, 8, 3))
    for idx in range(min(len(boxes), max_boxes)):
        color = "#7aa6ff" if idx < len(names) and names[idx] in {"car", "truck", "bus", "trailer"} else "#b0b0b0"
        xy = corners[idx, [0, 3, 7, 4, 0], :2]
        ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=0.9, alpha=0.45)


def draw_ego_box(ax):
    ego_box = np.array([[0.0, 0.0, 0.0, 1.73, 4.08, 1.56, 0.0]], dtype=np.float32)
    corners = box3d_to_corners(ego_box)[0]
    xy = corners[[0, 3, 7, 4, 0], :2]
    ax.plot(xy[:, 0], xy[:, 1], color="#d62728", linewidth=1.8, alpha=0.95)


def draw_map(ax, info: dict):
    map_annos = info.get("map_annos", {})
    for label, lines in map_annos.items():
        for line in lines:
            line = np.asarray(line, dtype=np.float32)
            if len(line) < 2:
                continue
            ax.plot(
                line[:, 0],
                line[:, 1],
                color=MAP_COLORS.get(int(label), "#444444"),
                linewidth=1.2,
                alpha=0.9,
            )


def build_explanation_lines(record: dict):
    lines = [
        f"combined: {record.get('combined_behavior_label')}",
        f"coarse/fine: {record.get('coarse_command_name')} / {record.get('fine_behavior_modifier')}",
        f"path/speed/cause: {record.get('path_label')} / {record.get('speed_label')} / {record.get('cause_label')}",
        f"interaction: {record.get('interaction_state')}",
        f"heading: {record.get('signed_heading_delta')} deg",
        f"lateral/progress: {record.get('lateral_shift')} / {record.get('longitudinal_progress')} m",
        f"speed now/end: {record.get('speed_now')} / {record.get('future_end_speed')} m/s",
        f"lead_dist: {record.get('lead_distance')}",
        f"flags lead/cross/merge/stopline/intersection: "
        f"{int(bool(record.get('same_lane_lead_found')))} / "
        f"{int(bool(record.get('crossing_conflict_flag')))} / "
        f"{int(bool(record.get('merge_conflict_flag')))} / "
        f"{int(bool(record.get('stopline_proximity_flag')))} / "
        f"{int(bool(record.get('intersection_flag')))}",
        f"confidence: {record.get('confidence_score')}",
    ]
    candidates = record.get("raw_modifier_candidates", [])
    if candidates:
        top = candidates[0]
        lines.append(
            "best modifier reason: "
            f"{top.get('modifier')} | {top.get('reason')}"
        )
    for rule in record.get("triggered_rules", [])[:5]:
        lines.append(f"rule: {rule}")
    return lines


def render_bev_example(record: dict, info: dict, out_path: Path):
    ego_path = reconstruct_ego_path(info)
    ego_future_steps = valid_steps_from_mask(info.get("gt_ego_fut_masks"))
    agent_paths = reconstruct_agent_paths(info, max_future_steps=ego_future_steps)
    relevant_agents = select_relevant_agents(record, agent_paths, ego_path, top_k=6)
    fig, ax = plt.subplots(figsize=(7.6, 7.6))
    ax.set_facecolor("#ffffff")
    ax.set_xlim(-22, 22)
    ax.set_ylim(-12, 42)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    draw_map(ax, info)
    draw_agent_boxes(ax, info, max_boxes=256)
    draw_ego_box(ax)

    cmap = plt.get_cmap("Set2")
    for idx, item in enumerate(agent_paths):
        path = item["path"]
        if len(path) == 0:
            continue
        if item in relevant_agents:
            color = cmap(relevant_agents.index(item) % 8)
            ax.plot(path[:, 0], path[:, 1], color=color, linewidth=2.0, alpha=0.9, solid_capstyle="round")
            ax.scatter(path[0, 0], path[0, 1], s=18, color=color, zorder=4)
            ax.text(
                path[0, 0] + 0.35,
                path[0, 1] + 0.35,
                item["name"],
                color="#111111",
                fontsize=8.5,
                ha="left",
                va="bottom",
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 0.25},
                zorder=7,
            )
        else:
            ax.plot(path[:, 0], path[:, 1], color="#bdbdbd", linewidth=1.0, alpha=0.3, solid_capstyle="round")

    ax.plot(ego_path[:, 0], ego_path[:, 1], color="#d62728", linewidth=3.2, alpha=0.98, solid_capstyle="round", zorder=5)
    ax.scatter([0], [0], s=34, color="#111111", zorder=6)
    if len(ego_path) > 1:
        ax.scatter(ego_path[-1, 0], ego_path[-1, 1], s=28, color="#d62728", zorder=6)

    ax.set_title(record["combined_behavior_label"], fontsize=15, pad=10, color="#111111")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    label_root = Path(args.label_root)
    output_dir = Path(args.output_dir)
    stats_dir = output_dir / "stats"
    bev_dir = output_dir / "bev_by_combined"
    stats_dir.mkdir(parents=True, exist_ok=True)
    bev_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(label_root / "full" / "train" / "behavior_labels.jsonl")
    val_rows = load_jsonl(label_root / "full" / "val" / "behavior_labels.jsonl")
    rows = train_rows + val_rows

    train_infos = load_pickle(Path(args.train_info))["infos"]
    val_infos = load_pickle(Path(args.val_info))["infos"]
    bundles = {"train": train_infos, "val": val_infos}

    coarse_counter = Counter(row["coarse_command_name"] for row in rows)
    fine_counter = Counter(
        row["fine_behavior_modifier"] if row["fine_behavior_modifier"] is not None else "missing"
        for row in rows
    )
    combined_counter = Counter(
        row["combined_behavior_label"] if row["combined_behavior_label"] is not None else "missing"
        for row in rows
    )

    plot_counter(
        coarse_counter,
        "Coarse Command Distribution",
        stats_dir / "coarse_command_name_counts.png",
        "#4c78a8",
    )
    plot_counter(
        fine_counter,
        "Fine Behavior Modifier Distribution",
        stats_dir / "fine_behavior_modifier_counts.png",
        "#f58518",
    )
    plot_counter(
        combined_counter,
        "Combined Behavior Label Distribution",
        stats_dir / "combined_behavior_label_counts.png",
        "#54a24b",
    )
    plot_stacked(rows, stats_dir / "coarse_vs_fine_stacked.png")

    grouped = defaultdict(list)
    for row in rows:
        label = row["combined_behavior_label"] if row["combined_behavior_label"] is not None else "missing"
        grouped[label].append(row)

    summary = {
        "num_rows": len(rows),
        "num_combined_labels": len(grouped),
        "coarse_counter": dict(coarse_counter),
        "fine_counter": dict(fine_counter),
        "combined_counter": dict(combined_counter),
    }

    for label, label_rows in sorted(grouped.items()):
        safe_label = label.replace("/", "_")
        label_dir = bev_dir / safe_label
        label_dir.mkdir(parents=True, exist_ok=True)
        picked = sorted(
            label_rows,
            key=lambda row: (
                -float(row.get("confidence_score", 0.0)),
                row.get("sample_token", ""),
            ),
        )[: args.examples_per_label]
        for rank, record in enumerate(picked):
            split = record["split"]
            info = bundles[split][record["info_index"]]
            out_path = label_dir / f"{rank:02d}_{split}_{record['sample_token']}.png"
            render_bev_example(record, info, out_path)

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved stats to {stats_dir}")
    print(f"Saved BEV examples to {bev_dir}")
    print(f"Summary saved to {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
