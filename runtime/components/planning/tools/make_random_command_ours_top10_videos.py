import argparse
import csv
import importlib
import io
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mmcv
import numpy as np
import torch
from mmcv import Config
from mmcv.utils import import_modules_from_strings
from mmdet.datasets import build_dataset
from nuscenes.utils.geometry_utils import view_points
from shapely.geometry import Polygon
from tqdm import tqdm

from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import get_yaw
from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners
from tools.visualization.bev_render import BEVRender


DEFAULT_CONFIG = "projects/configs/planning_configs/planning_small_stage2.py"
DEFAULT_RANDOM_RESULTS = "work_dirs/planning_small_stage2/eval_random_seed0/results.pkl"
DEFAULT_OURS_RESULTS = (
    "work_dirs/planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_predcmd_prior3_eval/"
    "eval_iter1200_predcmd_best/results.pkl"
)
DEFAULT_OUT_DIR = "outputs/random_command_top_videos"
COMMAND_NAMES = ("right", "left", "straight")

PLOT_CHOICES = dict(
    draw_pred=True,
    det=True,
    track=True,
    motion=True,
    map=True,
    planning=True,
)

COLORS_RGB = {
    "random": (230, 40, 40),
    "ours": (20, 165, 230),
    "gt": (40, 190, 85),
    "future_box": (150, 70, 210),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Render longer official-style top-k planning comparison videos with "
            "front-camera projected final_planning and BEV future obstacle boxes."
        )
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--random-results", default=DEFAULT_RANDOM_RESULTS)
    parser.add_argument("--ours-results", default=DEFAULT_OURS_RESULTS)
    parser.add_argument("--selection-csv", default=None)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--candidate-label", default="ours predicted command")
    parser.add_argument("--command-seed", type=int, default=0)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max-width", type=int, default=2200)
    parser.add_argument(
        "--highlight-collisions",
        action="store_true",
        help="Highlight metric collision ego footprints and hit fut_boxes on the selected center frame.",
    )
    parser.add_argument(
        "--highlight-front-collisions",
        action="store_true",
        help="Highlight front-camera projections of metric-hit fut_boxes on the selected center frame.",
    )
    return parser.parse_args()


def load_config(path):
    cfg = Config.fromfile(path)
    if cfg.get("custom_imports", None):
        import_modules_from_strings(**cfg["custom_imports"])
    if getattr(cfg, "plugin", False):
        if hasattr(cfg, "plugin_dir"):
            module_path = ".".join(os.path.dirname(cfg.plugin_dir).split("/"))
        else:
            module_path = ".".join(os.path.dirname(path).split("/"))
        importlib.import_module(module_path)
    return cfg


def load_results(path):
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu")
    return mmcv.load(path)


def unwrap_result(results, idx):
    result = results[idx]
    if "img_bbox" in result:
        result = result["img_bbox"]
    return result


def as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def final_plan(result):
    plan = as_numpy(result["final_planning"]).astype(np.float32)
    if plan.ndim == 3:
        plan = np.squeeze(plan, axis=0)
    return plan[:6, :2]


def gt_plan(data):
    mask = np.asarray(data["gt_ego_fut_masks"][:6]).astype(bool)
    offsets = np.asarray(data["gt_ego_fut_trajs"][:6, :2]).astype(np.float32)
    plan = offsets.cumsum(axis=0)
    if not mask.all():
        plan = plan[mask]
    return plan


def read_selection(path, topk):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    rows.sort(key=lambda r: int(r["rank"]))
    return rows[:topk]


def command_name(command):
    if command is None:
        return "unknown"
    command = int(command)
    if 0 <= command < len(COMMAND_NAMES):
        return COMMAND_NAMES[command]
    return f"unknown({command})"


def reconstruct_random_commands(num_samples, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return torch.randint(0, len(COMMAND_NAMES), (num_samples,), generator=generator).numpy()


def result_command_prob(result):
    for key in ("effective_command_prob", "policy_command_prob", "raw_policy_command_prob"):
        if key in result:
            prob = as_numpy(result[key]).astype(np.float32).reshape(-1)
            if prob.size >= 3:
                return key, prob[:3]
    return None, None


def result_command_info(result, fallback_command=None, fallback_source="fallback"):
    key, prob = result_command_prob(result)
    if prob is not None:
        cmd = int(prob.argmax())
        prob_text = "/".join(f"{p:.2f}" for p in prob)
        return command_name(cmd), f"{key}={prob_text}", key, cmd
    if fallback_command is not None:
        cmd = int(fallback_command)
        return command_name(cmd), "", fallback_source, cmd
    return "unknown", "", "missing", -1


def result_command_string(result):
    name, prob_text, _, _ = result_command_info(result)
    return name, prob_text


def compact_prob_text(prob_text):
    if not prob_text:
        return ""
    return prob_text.split("=", 1)[-1]


def gt_command(data):
    return int(np.asarray(data["gt_ego_fut_cmd"]).argmax())


def l2_steps_for_data(data, plan):
    plan = np.asarray(plan, dtype=np.float32)[:6, :2]
    offsets = np.asarray(data["gt_ego_fut_trajs"][:6, :2], dtype=np.float32)
    gt = offsets.cumsum(axis=0)
    mask = np.asarray(data["gt_ego_fut_masks"][:6], dtype=np.float32)
    while mask.ndim > 1:
        mask = mask[..., 0]
    l2 = np.sqrt(((plan - gt) ** 2).sum(axis=-1)) * mask
    return l2.astype(np.float32)


def raw_collision_hits(data, plan, allowed_steps=None):
    fut_boxes = data.get("fut_boxes", [])
    if not fut_boxes:
        return []
    allowed = set(range(6)) if allowed_steps is None else set(int(s) for s in allowed_steps)
    ego_boxes = metric_ego_boxes(np.asarray(plan, dtype=np.float32)[:6, :2])
    ego_corners = corners_to_numpy(box3d_to_corners(ego_boxes))[:, [0, 3, 7, 4, 0], :2]
    hits = []
    for step in range(min(6, len(fut_boxes), len(ego_corners))):
        if step not in allowed:
            continue
        boxes = np.asarray(fut_boxes[step])
        if boxes.size == 0:
            continue
        full_corners = corners_to_numpy(box3d_to_corners(torch.as_tensor(boxes).float()))
        box_corners = full_corners[:, [0, 3, 7, 4, 0], :2]
        ego_poly = Polygon([(float(p[0]), float(p[1])) for p in ego_corners[step]])
        for box_index, poly in enumerate(box_corners):
            box_poly = Polygon([(float(p[0]), float(p[1])) for p in poly])
            if not ego_poly.intersects(box_poly):
                continue
            hits.append(
                {
                    "step": step,
                    "box_index": box_index,
                    "area": float(ego_poly.intersection(box_poly).area),
                    "box_corners": full_corners[box_index],
                    "bev_poly": poly,
                    "ego_poly": ego_corners[step],
                }
            )
    return hits


def collision_hits_for_plan(data, plan, exclude_gt=True):
    hits = raw_collision_hits(data, plan)
    if not exclude_gt or not hits:
        return hits
    gt_steps = {hit["step"] for hit in raw_collision_hits(data, gt_plan(data))}
    return [hit for hit in hits if hit["step"] not in gt_steps]


def steps_string_from_hits(hits):
    flags = ["0"] * 6
    for hit in hits:
        if 0 <= hit["step"] < 6:
            flags[hit["step"]] = "1"
    return "".join(flags)


def front_hit_stats(data, hits):
    raw_areas = []
    boxes = []
    visible_steps = []
    max_score = 0.0
    h, w = 900, 1600
    for hit in hits:
        uv, in_front = project_lidar_points_to_front(data, hit["box_corners"])
        visible = uv[in_front]
        if len(visible) == 0:
            continue
        x1 = max(0, float(np.floor(visible[:, 0].min())))
        y1 = max(0, float(np.floor(visible[:, 1].min())))
        x2 = min(w - 1, float(np.ceil(visible[:, 0].max())))
        y2 = min(h - 1, float(np.ceil(visible[:, 1].max())))
        if x2 <= 0 or y2 <= 0 or x1 >= w - 1 or y1 >= h - 1:
            continue
        if x2 - x1 < 6 or y2 - y1 < 6:
            continue
        area = float((x2 - x1) * (y2 - y1))
        raw_areas.append(area)
        boxes.append(f"{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}")
        visible_steps.append(hit["step"] + 1)
        max_score = max(max_score, area ** 0.5)
    return {
        "visible_steps": visible_steps,
        "visible_count": len(visible_steps),
        "raw_areas": raw_areas,
        "boxes": boxes,
        "max_score": max_score,
        "sum_score": float(sum(a ** 0.5 for a in raw_areas)),
    }


def write_selection_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_random_ours_selection(dataset, random_results, ours_results, command_seed, topk):
    random_cmds = reconstruct_random_commands(len(dataset), command_seed)
    rows = []
    for idx in tqdm(range(min(len(dataset), len(random_results), len(ours_results))), desc="select random crash / ours avoid"):
        data = dataset.get_data_info(idx)
        random_result = unwrap_result(random_results, idx)
        ours_result = unwrap_result(ours_results, idx)
        random_plan = final_plan(random_result)
        ours_plan = final_plan(ours_result)
        random_hits = collision_hits_for_plan(data, random_plan, exclude_gt=True)
        ours_hits = collision_hits_for_plan(data, ours_plan, exclude_gt=True)
        if not random_hits or ours_hits:
            continue
        front_stats = front_hit_stats(data, random_hits)
        if front_stats["visible_count"] == 0:
            continue

        random_l2_steps = l2_steps_for_data(data, random_plan)
        ours_l2_steps = l2_steps_for_data(data, ours_plan)
        random_l2 = float(random_l2_steps.mean())
        ours_l2 = float(ours_l2_steps.mean())
        l2_delta = random_l2 - ours_l2
        random_col_steps = steps_string_from_hits(random_hits)
        ours_col_steps = steps_string_from_hits(ours_hits)
        random_hit_steps = sorted({hit["step"] + 1 for hit in random_hits})
        random_cmd = int(random_cmds[idx])
        random_cmd_name, random_prob_text, random_source, random_cmd_idx = result_command_info(
            random_result,
            fallback_command=random_cmd,
            fallback_source=f"seed{command_seed}_torch_generator_reconstruction",
        )
        ours_cmd_name, ours_prob_text, ours_source, ours_cmd_idx = result_command_info(ours_result)
        hit_count = len(random_hit_steps)
        score = (
            100000.0
            + front_stats["visible_count"] * 5000.0
            + front_stats["max_score"] * 120.0
            + hit_count * 1000.0
            + max(0.0, l2_delta) * 80.0
        )
        rows.append(
            {
                "rank": 0,
                "idx": idx,
                "token": dataset.data_infos[idx].get("token", ""),
                "scene_token": dataset.data_infos[idx].get("scene_token", ""),
                "command": command_name(gt_command(data)),
                "gt_command": command_name(gt_command(data)),
                "random_command": random_cmd_name,
                "random_command_idx": random_cmd_idx,
                "random_command_prob": random_prob_text,
                "random_command_source": random_source,
                "ours_command": ours_cmd_name,
                "ours_command_idx": ours_cmd_idx,
                "ours_command_prob": ours_prob_text,
                "ours_command_source": ours_source,
                "reason": "random_command_crash_ours_avoid_frontcam_visible",
                "score": f"{score:.6f}",
                "l2_delta": f"{l2_delta:.6f}",
                "col_delta_percent": f"{(hit_count / 6.0) * 100.0:.6f}",
                "baseline_l2": f"{random_l2:.6f}",
                "best_l2": f"{ours_l2:.6f}",
                "baseline_col_percent": f"{(hit_count / 6.0) * 100.0:.6f}",
                "best_col_percent": "0.000000",
                "baseline_col_any": True,
                "best_col_any": False,
                "baseline_col_steps": random_col_steps,
                "best_col_steps": ours_col_steps,
                "baseline_l2_steps": " ".join(f"{v:.4f}" for v in random_l2_steps),
                "best_l2_steps": " ".join(f"{v:.4f}" for v in ours_l2_steps),
                "present_score": f"{score:.6f}",
                "hit_steps": " ".join(str(s) for s in random_hit_steps),
                "hit_step_count": hit_count,
                "late_hit_count": sum(1 for s in random_hit_steps if s >= 5),
                "midlate_hit_count": sum(1 for s in random_hit_steps if s >= 3),
                "overlap_area_sum": f"{sum(hit['area'] for hit in random_hits):.6f}",
                "overlap_area_max": f"{max(hit['area'] for hit in random_hits):.6f}",
                "overlap_area_steps": " ".join(f"{hit['area']:.5f}" for hit in random_hits),
                "hit_counts": " ".join(
                    str(sum(1 for hit in random_hits if hit["step"] == step)) for step in range(6)
                ),
                "hit_details": " | ".join(
                    f"t{hit['step'] + 1}:box{hit['box_index']} area={hit['area']:.4f}"
                    for hit in random_hits
                ),
                "front_score": f"{front_stats['sum_score']:.6f}",
                "front_visible_hit_steps": " ".join(str(s) for s in front_stats["visible_steps"]),
                "front_max_hit_score": f"{front_stats['max_score']:.6f}",
                "front_sum_hit_score": f"{front_stats['sum_score']:.6f}",
                "front_baseline_visible_count": front_stats["visible_count"],
                "front_max_path_sep_px": "0.000",
                "front_hit_raw_areas": " ".join(f"{a:.1f}" for a in front_stats["raw_areas"]),
                "front_hit_bboxes": " | ".join(front_stats["boxes"]),
            }
        )
    rows.sort(key=lambda r: float(r["score"]), reverse=True)
    for rank, row in enumerate(rows[:topk], start=1):
        row["rank"] = rank
    return rows[:topk]


def frame_label_row(data, random_result, ours_result, random_plan, ours_plan, fallback_random_command=None):
    random_hits = collision_hits_for_plan(data, random_plan, exclude_gt=True)
    ours_hits = collision_hits_for_plan(data, ours_plan, exclude_gt=True)
    random_l2_steps = l2_steps_for_data(data, random_plan)
    ours_l2_steps = l2_steps_for_data(data, ours_plan)
    random_l2 = float(random_l2_steps.mean())
    ours_l2 = float(ours_l2_steps.mean())
    random_hit_steps = sorted({hit["step"] + 1 for hit in random_hits})
    ours_hit_steps = sorted({hit["step"] + 1 for hit in ours_hits})
    random_cmd_name, random_prob_text, random_source, random_cmd_idx = result_command_info(
        random_result,
        fallback_command=fallback_random_command,
        fallback_source="seed_torch_generator_reconstruction",
    )
    ours_cmd_name, ours_prob_text, ours_source, ours_cmd_idx = result_command_info(ours_result)
    return {
        "command": command_name(gt_command(data)),
        "gt_command": command_name(gt_command(data)),
        "random_command": random_cmd_name,
        "random_command_idx": random_cmd_idx,
        "random_command_prob": random_prob_text,
        "random_command_source": random_source,
        "ours_command": ours_cmd_name,
        "ours_command_idx": ours_cmd_idx,
        "ours_command_prob": ours_prob_text,
        "ours_command_source": ours_source,
        "l2_delta": f"{random_l2 - ours_l2:.6f}",
        "col_delta_percent": f"{((len(random_hit_steps) - len(ours_hit_steps)) / 6.0) * 100.0:.6f}",
        "baseline_l2": f"{random_l2:.6f}",
        "best_l2": f"{ours_l2:.6f}",
        "baseline_col_percent": f"{(len(random_hit_steps) / 6.0) * 100.0:.6f}",
        "best_col_percent": f"{(len(ours_hit_steps) / 6.0) * 100.0:.6f}",
        "baseline_col_any": bool(random_hit_steps),
        "best_col_any": bool(ours_hit_steps),
        "baseline_col_steps": steps_string_from_hits(random_hits),
        "best_col_steps": steps_string_from_hits(ours_hits),
    }


def same_scene_window(dataset, center_idx, radius):
    center_scene = dataset.data_infos[center_idx].get("scene_token")
    start = max(0, center_idx - radius)
    end = min(len(dataset), center_idx + radius + 1)
    return [
        idx
        for idx in range(start, end)
        if dataset.data_infos[idx].get("scene_token") == center_scene
    ]


def fig_to_rgb(fig):
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)
    return rgba[:, :, :3].copy()


def draw_future_boxes(ax, data, alpha=0.20):
    fut_boxes = data.get("fut_boxes", [])
    if not fut_boxes:
        return
    cmap = matplotlib.colormaps["plasma"]
    for step, boxes in enumerate(fut_boxes[:6]):
        boxes = np.asarray(boxes)
        if boxes.size == 0:
            continue
        corners = box3d_to_corners(boxes)[:, [0, 3, 7, 4, 0], :2]
        color = cmap(0.20 + 0.75 * step / max(1, len(fut_boxes[:6]) - 1))
        for poly in corners:
            ax.plot(
                poly[:, 0],
                poly[:, 1],
                color=color,
                linewidth=1.0,
                alpha=alpha + 0.05 * step,
                zorder=1,
            )


def yaw_from_segment(prev_xy, curr_xy, next_xy=None):
    if next_xy is not None:
        vec = next_xy - prev_xy
    else:
        vec = curr_xy - prev_xy
    if float(np.linalg.norm(vec)) < 1e-3:
        return np.pi / 2.0
    return float(np.arctan2(vec[1], vec[0]))


def draw_ego_footprints(ax, plan, color, alpha=0.15):
    plan = np.asarray(plan, dtype=np.float32)
    if plan.size == 0:
        return
    points = np.concatenate([np.zeros((1, 2), dtype=np.float32), plan], axis=0)
    length = 4.084
    width = 1.85
    local = np.array(
        [
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
            [length / 2, width / 2],
            [-length / 2, width / 2],
            [-length / 2, -width / 2],
        ],
        dtype=np.float32,
    )
    for i in range(1, len(points)):
        prev_xy = points[max(0, i - 1)]
        next_xy = points[i + 1] if i + 1 < len(points) else None
        yaw = yaw_from_segment(prev_xy, points[i], next_xy)
        rot = np.array(
            [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]],
            dtype=np.float32,
        )
        poly = local @ rot.T + points[i]
        ax.fill(poly[:, 0], poly[:, 1], color=color, alpha=alpha, zorder=3)
        ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=0.8, alpha=min(1.0, alpha + 0.35), zorder=4)


def draw_final_plan_bev(ax, plan, color, label):
    plan = np.asarray(plan, dtype=np.float32)
    points = np.concatenate([np.zeros((1, 2), dtype=np.float32), plan], axis=0)
    ax.plot(points[:, 0], points[:, 1], color=color, linewidth=3.0, label=label, zorder=6)
    ax.scatter(points[1:, 0], points[1:, 1], color=color, s=38, marker="o", zorder=7)
    draw_ego_footprints(ax, plan, color, alpha=0.13)


def metric_ego_boxes(plan):
    plan_t = torch.as_tensor(np.asarray(plan, dtype=np.float32)).float()
    yaw = get_yaw(plan_t)
    ego_box = plan_t.new_zeros((plan_t.shape[0], 7))
    ego_box[:, :2] = plan_t
    ego_box[:, 3:6] = ego_box.new_tensor([4.084, 1.85, 1.56])
    ego_box[:, 6] = yaw
    ego_box[:, 0] += 0.5 * torch.cos(ego_box[:, 6])
    ego_box[:, 1] += 0.5 * torch.sin(ego_box[:, 6])
    return ego_box


def parse_collision_steps(row):
    steps = str(row.get("baseline_col_steps", "")).strip()
    return [i for i, value in enumerate(steps[:6]) if value == "1"]


def corners_to_numpy(corners):
    if isinstance(corners, torch.Tensor):
        return corners.detach().cpu().numpy()
    return np.asarray(corners)


def metric_collision_hits(data, plan, row):
    collision_steps = parse_collision_steps(row)
    if not collision_steps:
        return []

    fut_boxes = data.get("fut_boxes", [])
    if not fut_boxes:
        return []

    ego_boxes = metric_ego_boxes(plan)
    ego_corners = corners_to_numpy(box3d_to_corners(ego_boxes))[:, [0, 3, 7, 4, 0], :2]
    hits = []
    for step in collision_steps:
        if step >= len(fut_boxes):
            continue
        boxes = np.asarray(fut_boxes[step])
        if boxes.size == 0:
            continue
        full_corners = corners_to_numpy(box3d_to_corners(torch.as_tensor(boxes).float()))
        box_corners = full_corners[:, [0, 3, 7, 4, 0], :2]
        ego_poly = Polygon([(float(p[0]), float(p[1])) for p in ego_corners[step]])
        for box_index, poly in enumerate(box_corners):
            box_poly = Polygon([(float(p[0]), float(p[1])) for p in poly])
            if not ego_poly.intersects(box_poly):
                continue
            hits.append(
                {
                    "step": step,
                    "box_index": box_index,
                    "area": float(ego_poly.intersection(box_poly).area),
                    "box_corners": full_corners[box_index],
                    "bev_poly": poly,
                    "ego_poly": ego_corners[step],
                }
            )
    return hits


def draw_metric_collision_highlight(ax, data, plan, row):
    hits = metric_collision_hits(data, plan, row)
    if not hits:
        return

    highlighted_steps = []
    highlighted_ego_steps = set()
    for hit in hits:
        poly = hit["bev_poly"]
        ax.fill(poly[:, 0], poly[:, 1], color="#ffd400", alpha=0.36, zorder=10)
        ax.plot(poly[:, 0], poly[:, 1], color="#ff7a00", linewidth=3.2, zorder=11)

        if hit["step"] in highlighted_ego_steps:
            continue
        highlighted_ego_steps.add(hit["step"])
        highlighted_steps.append(hit["step"] + 1)
        ego_poly = hit["ego_poly"]
        ax.fill(ego_poly[:, 0], ego_poly[:, 1], color="#ff2020", alpha=0.28, zorder=12)
        ax.plot(ego_poly[:, 0], ego_poly[:, 1], color="#b00000", linewidth=3.0, zorder=13)
        ax.text(
            ego_poly[0, 0],
            ego_poly[0, 1],
            f"col t{hit['step'] + 1}",
            fontsize=11,
            color="#7a0000",
            bbox=dict(facecolor="white", alpha=0.78, edgecolor="#b00000"),
            zorder=14,
        )

    if highlighted_steps:
        ax.text(
            -16.5,
            27.2,
            "yellow: hit fut_box, red: random-command metric ego box",
            fontsize=10,
            color="#7a0000",
            bbox=dict(facecolor="white", alpha=0.78, edgecolor="#b00000"),
            zorder=15,
        )


def render_bev_image(
    renderer,
    data,
    result,
    title,
    plan=None,
    plan_color=None,
    is_gt=False,
    collision_row=None,
):
    renderer.reset_canvas()
    if is_gt:
        renderer.draw_detection_gt(data)
        renderer.draw_motion_gt(data)
        renderer.draw_map_gt(data)
        renderer.draw_planning_gt(data)
    else:
        renderer.draw_detection_pred(result)
        renderer.draw_track_pred(result)
        renderer.draw_motion_pred(result)
        renderer.draw_map_pred(result)
        if plan is not None:
            draw_final_plan_bev(renderer.axes, plan, plan_color, title)
            if collision_row is not None:
                draw_metric_collision_highlight(renderer.axes, data, plan, collision_row)
    draw_future_boxes(renderer.axes, data)
    renderer._render_sdc_car()
    renderer.axes.set_title(title, fontsize=18, pad=8)
    renderer.axes.text(
        -16.5,
        30.0,
        "purple boxes: fut_boxes used by obj_box_col",
        fontsize=10,
        color="black",
        bbox=dict(facecolor="white", alpha=0.70, edgecolor="none"),
        zorder=10,
    )
    image = fig_to_rgb(renderer.fig)
    plt.close(renderer.fig)
    return image


def load_front_image(data):
    img_path = data["img_filename"][0]
    image = cv2.imread(img_path)
    if image is None:
        image = np.zeros((900, 1600, 3), dtype=np.uint8)
        cv2.putText(image, f"missing: {img_path}", (40, 450), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def interpolate_path(points, points_per_step=18):
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 2:
        return points
    dense = []
    for i in range(len(points) - 1):
        for k in range(points_per_step):
            t = k / float(points_per_step)
            dense.append((1.0 - t) * points[i] + t * points[i + 1])
    dense.append(points[-1])
    return np.asarray(dense, dtype=np.float32)


def project_plan_to_front(data, plan):
    plan = np.asarray(plan, dtype=np.float32)
    xy = np.concatenate([np.zeros((1, 2), dtype=np.float32), plan], axis=0)
    xy = interpolate_path(xy, points_per_step=18)
    z = np.ones((xy.shape[0], 1), dtype=np.float32) * -1.8
    xyz = np.concatenate([xy, z], axis=1)
    cam_intrinsic = np.asarray(data["cam_intrinsic"][0])
    extrinsic = np.asarray(data["lidar2cam"][0])
    trans = extrinsic[3, :3]
    cam_points = xyz @ extrinsic[:3, :3] + trans
    in_front = cam_points[:, 2] > 0.1
    uv = view_points(cam_points.T, cam_intrinsic, normalize=True)[:2, :].T
    return uv, in_front


def project_lidar_points_to_front(data, xyz):
    xyz = np.asarray(xyz, dtype=np.float32)
    cam_intrinsic = np.asarray(data["cam_intrinsic"][0])
    extrinsic = np.asarray(data["lidar2cam"][0])
    trans = extrinsic[3, :3]
    cam_points = xyz @ extrinsic[:3, :3] + trans
    in_front = cam_points[:, 2] > 0.1
    uv = view_points(cam_points.T, cam_intrinsic, normalize=True)[:2, :].T
    return uv, in_front


def draw_front_collision_boxes(image, data, baseline_plan, row):
    hits = metric_collision_hits(data, baseline_plan, row)
    if not hits:
        return image

    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    h, w = out.shape[:2]
    for hit in hits:
        uv, in_front = project_lidar_points_to_front(data, hit["box_corners"])
        visible = uv[in_front]
        if len(visible) == 0:
            continue
        x1 = max(0, int(np.floor(visible[:, 0].min())))
        y1 = max(0, int(np.floor(visible[:, 1].min())))
        x2 = min(w - 1, int(np.ceil(visible[:, 0].max())))
        y2 = min(h - 1, int(np.ceil(visible[:, 1].max())))
        if x2 <= 0 or y2 <= 0 or x1 >= w - 1 or y1 >= h - 1:
            continue
        if x2 - x1 < 6 or y2 - y1 < 6:
            continue
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 215, 255), 4, cv2.LINE_AA)
        cv2.putText(
            out,
            f"metric hit t{hit['step'] + 1}",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 120, 255),
            2,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def draw_projected_plan(image, data, plan, color_rgb, label, y_offset):
    uv, mask = project_plan_to_front(data, plan)
    color_bgr = tuple(int(c) for c in color_rgb[::-1])
    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    h, w = out.shape[:2]
    prev = None
    for point, valid in zip(uv, mask):
        if not valid:
            prev = None
            continue
        x, y = int(round(point[0])), int(round(point[1]))
        visible = -1000 <= x <= w + 1000 and -1000 <= y <= h + 1000
        if visible:
            cv2.circle(out, (x, y), 5, color_bgr, -1, cv2.LINE_AA)
            if prev is not None:
                cv2.line(out, prev, (x, y), color_bgr, 4, cv2.LINE_AA)
            prev = (x, y)
        else:
            prev = None
    cv2.rectangle(out, (24, y_offset - 28), (420, y_offset + 10), (255, 255, 255), -1)
    cv2.circle(out, (45, y_offset - 8), 8, color_bgr, -1, cv2.LINE_AA)
    cv2.putText(out, label, (65, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color_bgr, 2, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def render_front_panel(
    data,
    baseline_plan,
    candidate_plan,
    candidate_label,
    rank,
    center_idx,
    idx,
    row,
    highlight_front_collisions=False,
):
    image = load_front_image(data)
    if highlight_front_collisions:
        image = draw_front_collision_boxes(image, data, baseline_plan, row)
    image = draw_projected_plan(image, data, gt_plan(data), COLORS_RGB["gt"], "GT", 42)
    image = draw_projected_plan(image, data, baseline_plan, COLORS_RGB["random"], "random command final_planning", 82)
    image = draw_projected_plan(image, data, candidate_plan, COLORS_RGB["ours"], f"{candidate_label} final_planning", 122)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    col_steps = ""
    if row.get("baseline_col_steps") and row.get("best_col_steps"):
        col_steps = f" | Bcol {row['baseline_col_steps']} -> Ocol {row['best_col_steps']}"
    command_line = (
        f"GT {row.get('gt_command', row.get('command', 'unknown'))} | "
        f"random actual {row.get('random_command', 'unknown')} | "
        f"ours {row.get('ours_command', 'unknown')}"
    )
    random_prob = compact_prob_text(row.get("random_command_prob", ""))
    ours_prob = compact_prob_text(row.get("ours_command_prob", ""))
    if random_prob:
        command_line += f" | rprob {random_prob}"
    if ours_prob:
        command_line += f" | oprob {ours_prob}"
    title = (
        f"rank {rank:02d} center {center_idx} now {idx} ({idx - center_idx:+d}) | "
        f"{command_line} | dL2 {float(row['l2_delta']):+.3f}m | "
        f"dCol {float(row['col_delta_percent']):+.3f}%"
        f"{col_steps}"
    )
    cv2.rectangle(bgr, (0, bgr.shape[0] - 54), (bgr.shape[1], bgr.shape[0]), (255, 255, 255), -1)
    font_scale = 0.82
    while font_scale > 0.52:
        text_w = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0][0]
        if text_w <= bgr.shape[1] - 48:
            break
        font_scale -= 0.05
    cv2.putText(bgr, title, (24, bgr.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_to_height(image, target_h):
    h, w = image.shape[:2]
    if h == target_h:
        return image
    new_w = max(1, int(round(w * target_h / h)))
    return cv2.resize(image, (new_w, target_h), interpolation=cv2.INTER_AREA)


def resize_to_width(image, target_w):
    h, w = image.shape[:2]
    if w == target_w:
        return image
    new_h = max(1, int(round(h * target_w / w)))
    return cv2.resize(image, (target_w, new_h), interpolation=cv2.INTER_AREA)


def compose_frame(front, gt_bev, base_bev, cand_bev, max_width):
    bev_h = 900
    gt_bev = resize_to_height(gt_bev, bev_h)
    base_bev = resize_to_height(base_bev, bev_h)
    cand_bev = resize_to_height(cand_bev, bev_h)
    bottom = np.concatenate([gt_bev, base_bev, cand_bev], axis=1)
    front = resize_to_width(front, bottom.shape[1])
    frame = np.concatenate([front, bottom], axis=0)
    if frame.shape[1] > max_width:
        scale = max_width / frame.shape[1]
        frame = cv2.resize(
            frame,
            (max_width, int(round(frame.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    h, w = frame.shape[:2]
    frame = frame[: h - (h % 2), : w - (w % 2)]
    return frame


def write_video(frames, out_path, fps):
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    videos_dir = out_dir / "videos"
    frames_dir = out_dir / "center_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    dataset = build_dataset(cfg.data.test.eval_config)
    print(f"loading random command results: {args.random_results}", flush=True)
    baseline_results = load_results(args.random_results)
    print(f"loading {args.candidate_label}: {args.ours_results}", flush=True)
    candidate_results = load_results(args.ours_results)
    reconstructed_random_cmds = reconstruct_random_commands(len(dataset), args.command_seed)

    generated_selection = out_dir / f"top{args.topk}_summary.csv"
    if args.selection_csv:
        selected = read_selection(args.selection_csv, args.topk)
        shutil.copy2(args.selection_csv, generated_selection)
        src_metrics = Path(args.selection_csv).with_name("overall_metrics.txt")
        if src_metrics.exists():
            shutil.copy2(src_metrics, out_dir / "overall_metrics.txt")
    else:
        selected = build_random_ours_selection(
            dataset,
            baseline_results,
            candidate_results,
            args.command_seed,
            args.topk,
        )
        if not selected:
            raise RuntimeError("No random-command crash / ours-avoid front-camera-visible samples found.")
        write_selection_csv(generated_selection, selected)
    print("selected random command counts:", dict(Counter(row.get("random_command", "unknown") for row in selected)))
    print("selected ours command counts:", dict(Counter(row.get("ours_command", "unknown") for row in selected)))
    print(
        "selected random command sources:",
        dict(Counter(row.get("random_command_source", "unknown") for row in selected)),
    )

    renderer = BEVRender(PLOT_CHOICES, str(out_dir / "official_panels"))
    frame_label_rows = []
    for row in selected:
        rank = int(row["rank"])
        center_idx = int(row["idx"])
        frame_indices = same_scene_window(dataset, center_idx, args.window)
        frames = []
        for idx in tqdm(frame_indices, desc=f"render rank {rank:02d} idx {center_idx}"):
            data = dataset.get_data_info(idx)
            baseline = unwrap_result(baseline_results, idx)
            candidate = unwrap_result(candidate_results, idx)
            baseline_plan = final_plan(baseline)
            candidate_plan = final_plan(candidate)
            label_row = frame_label_row(
                data,
                baseline,
                candidate,
                baseline_plan,
                candidate_plan,
                fallback_random_command=int(reconstructed_random_cmds[idx]),
            )
            frame_label_rows.append(
                {
                    "rank": rank,
                    "center_idx": center_idx,
                    "idx": idx,
                    "relative_idx": idx - center_idx,
                    "gt_command": label_row.get("gt_command", "unknown"),
                    "random_command": label_row.get("random_command", "unknown"),
                    "random_command_idx": label_row.get("random_command_idx", -1),
                    "random_command_prob": label_row.get("random_command_prob", ""),
                    "random_command_source": label_row.get("random_command_source", ""),
                    "ours_command": label_row.get("ours_command", "unknown"),
                    "ours_command_idx": label_row.get("ours_command_idx", -1),
                    "ours_command_prob": label_row.get("ours_command_prob", ""),
                    "ours_command_source": label_row.get("ours_command_source", ""),
                    "l2_delta": label_row.get("l2_delta", ""),
                    "baseline_col_steps": label_row.get("baseline_col_steps", ""),
                    "best_col_steps": label_row.get("best_col_steps", ""),
                }
            )

            front = render_front_panel(
                data,
                baseline_plan,
                candidate_plan,
                args.candidate_label,
                rank,
                center_idx,
                idx,
                label_row,
                highlight_front_collisions=args.highlight_front_collisions and idx == center_idx,
            )
            gt_bev = render_bev_image(renderer, data, candidate, "Official GT BEV + fut_boxes", is_gt=True)
            base_bev = render_bev_image(
                renderer,
                data,
                baseline,
                "Random-command pred BEV + final_planning",
                plan=baseline_plan,
                plan_color=np.array(COLORS_RGB["random"]) / 255.0,
                is_gt=False,
                collision_row=label_row if args.highlight_collisions and idx == center_idx else None,
            )
            cand_bev = render_bev_image(
                renderer,
                data,
                candidate,
                f"{args.candidate_label} pred BEV + final_planning",
                plan=candidate_plan,
                plan_color=np.array(COLORS_RGB["ours"]) / 255.0,
                is_gt=False,
            )
            frame = compose_frame(front, gt_bev, base_bev, cand_bev, args.max_width)
            frames.append(frame)
            if idx == center_idx:
                cv2.imwrite(
                    str(frames_dir / f"rank{rank:02d}_idx{center_idx:04d}.jpg"),
                    cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                )

        out_path = videos_dir / f"rank{rank:02d}_idx{center_idx:04d}_{row['reason']}.mp4"
        write_video(frames, out_path, args.fps)
        print(f"wrote {out_path}", flush=True)

    frame_label_csv = out_dir / "frame_command_labels.csv"
    if frame_label_rows:
        with open(frame_label_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(frame_label_rows[0].keys()))
            writer.writeheader()
            writer.writerows(frame_label_rows)
        print(f"wrote {frame_label_csv}", flush=True)

    audit = out_dir / "visualization_audit.txt"
    audit.write_text(
        "\n".join(
            [
                f"candidate_label: {args.candidate_label}",
                f"random_results: {args.random_results}",
                f"candidate_results: {args.ours_results}",
                f"selection_csv: {generated_selection}",
                "prediction_path_source: results[idx]['img_bbox']['final_planning'] for both random-command and candidate",
                "command_text_source: frame-level labels; GT from current dataset idx gt_ego_fut_cmd; random from current idx saved random-results command probability argmax when present, otherwise torch.Generator seed reconstruction; ours from current idx saved command probability argmax.",
                "gt_path_source: dataset.get_data_info(idx)['gt_ego_fut_trajs']; shown only as green visual reference",
                "bev_official_methods: BEVRender.draw_detection_gt/pred, draw_motion_gt/pred, draw_map_gt/pred, draw_track_pred, _render_sdc_car",
                "bev_extra_overlay: fut_boxes from dataset.get_data_info(idx)['fut_boxes'], the same obstacle boxes used by obj_box_col metric",
                "note: BEVRender.draw_planning_pred is intentionally not used because it visualizes top-k planning_score trajectories; final_planning is overlaid directly to match evaluation.",
                f"highlight_collisions: {args.highlight_collisions}; when enabled, selected center-frame random-command BEV highlights metric ego footprint and intersecting fut_boxes.",
                f"highlight_front_collisions: {args.highlight_front_collisions}; when enabled, selected center-frame front camera highlights projected metric-hit fut_boxes.",
                f"window: +/-{args.window} same-scene frames, fps: {args.fps}",
            ]
        )
        + "\n"
    )
    print(f"wrote {audit}", flush=True)


if __name__ == "__main__":
    main()
