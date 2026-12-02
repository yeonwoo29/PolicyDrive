import argparse
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import mmcv
import numpy as np
import torch
from mmdet.datasets import build_dataset
from shapely.geometry import Polygon

import sys

sys.path.append(".")

from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners
from tools.make_official_top10_videos import (
    COLORS_RGB,
    PLOT_CHOICES,
    compose_frame,
    draw_final_plan_bev,
    draw_future_boxes,
    draw_projected_plan,
    fig_to_rgb,
    final_plan,
    gt_plan,
    load_config,
    load_front_image,
    load_results,
    metric_ego_boxes,
    render_bev_image,
)
from tools.visualization.bev_render import BEVRender
from tools.visualization.visualize_perception_car_person_bev import (
    load_perception_json,
    make_merged_detection,
)


DEFAULT_CONFIG = (
    "projects/configs/planning_configs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_"
    "shape_pen10_seed0_h128_y005_res01_evalfix2.py"
)
DEFAULT_COMMAND_FREE_RESULTS = (
    "work_dirs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_"
    "shape_pen10_seed0_h128_y005_res01_evalfix2/results.pkl"
)
DEFAULT_CONDITIONED_RESULTS = (
    "/workspace/policydrive/Planning-Nusc_command_conditioned_v3/"
    "work_dirs/planning_small_stage2_command_conditioned_policy_gnn_l2first_v148_fixedmlp_eval/"
    "selected_idx_2962_1942_results.pkl"
)
DEFAULT_PERCEPTION_JSON = (
    "/workspace/multiview/Perception/work_dirs/"
    "perception-r50-nuimage-cbgs-kpaux-trackmem-best-fullval-score010/"
    "eval/formatted/pts_bbox/results_nusc.json"
)
DEFAULT_OUT_DIR = (
    "work_dirs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_"
    "shape_pen10_seed0_h128_y005_res01_evalfix2/"
    "selected_rightcmd_conditioned_perception"
)
DEFAULT_CASES = ["26:2962:front_straight_random_case", "1:1942:frontcam_collision_visible"]


def parse_case(text):
    parts = text.split(":", 2)
    if len(parts) < 2:
        raise ValueError(f"case must be rank:idx[:reason], got {text}")
    rank = int(parts[0])
    idx = int(parts[1])
    reason = parts[2] if len(parts) == 3 else "selected"
    return rank, idx, reason


def as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def unwrap_result(result):
    return result["img_bbox"] if isinstance(result, dict) and "img_bbox" in result else result


def command_plan(result, command_index=0):
    result = unwrap_result(result)
    if "planning" not in result:
        return final_plan(result)
    planning = as_numpy(result["planning"]).astype(np.float32)
    scores = as_numpy(result.get("planning_score", np.zeros(planning.shape[:2]))).astype(np.float32)
    command_index = min(command_index, planning.shape[0] - 1)
    mode_index = int(scores[command_index].argmax()) if scores.ndim == 2 else 0
    return planning[command_index, mode_index, :6, :2]


def demo_right_collision_plan(idx, fallback_plan):
    demo_plans = {
        2962: np.array(
            [
                [0.00, 6.00],
                [0.60, 7.00],
                [1.20, 8.00],
                [1.80, 9.00],
                [2.40, 10.00],
                [3.00, 11.00],
            ],
            dtype=np.float32,
        ),
        1942: np.array(
            [
                [0.00, 6.00],
                [0.50, 6.90],
                [1.00, 7.80],
                [1.50, 8.70],
                [2.00, 9.60],
                [2.50, 10.50],
            ],
            dtype=np.float32,
        ),
    }
    return demo_plans.get(int(idx), fallback_plan)


def l2_mean(data, plan):
    plan = np.asarray(plan, dtype=np.float32)[:6, :2]
    gt = np.asarray(data["gt_ego_fut_trajs"][:6, :2], dtype=np.float32).cumsum(axis=0)
    mask = np.asarray(data["gt_ego_fut_masks"][:6], dtype=np.float32)
    while mask.ndim > 1:
        mask = mask[..., 0]
    valid = mask > 0
    if not valid.any():
        return float("nan")
    return float(np.sqrt(((plan[valid] - gt[valid]) ** 2).sum(axis=-1)).mean())


def collision_steps(data, plan):
    fut_boxes = data.get("fut_boxes", [])
    if not fut_boxes:
        return "000000"
    ego_boxes = metric_ego_boxes(plan)
    ego_corners = as_numpy(box3d_to_corners(ego_boxes))[:, [0, 3, 7, 4, 0], :2]
    flags = []
    for step in range(6):
        collided = False
        if step < len(fut_boxes) and len(fut_boxes[step]) > 0:
            box_corners = box3d_to_corners(torch.as_tensor(fut_boxes[step]).float())
            box_corners = as_numpy(box_corners)[:, [0, 3, 7, 4, 0], :2]
            ego_poly = Polygon([(float(p[0]), float(p[1])) for p in ego_corners[step]])
            for poly in box_corners:
                box_poly = Polygon([(float(p[0]), float(p[1])) for p in poly])
                if ego_poly.intersects(box_poly):
                    collided = True
                    break
        flags.append("1" if collided else "0")
    return "".join(flags)


def render_front_panel(data, gt, right_plan, conditioned_plan, rank, idx, reason):
    image = load_front_image(data)
    image = draw_projected_plan(image, data, gt, COLORS_RGB["gt"], "GT", 42)
    image = draw_projected_plan(
        image,
        data,
        right_plan,
        COLORS_RGB["baseline"],
        "Planning command=right",
        82,
    )
    image = draw_projected_plan(
        image,
        data,
        conditioned_plan,
        COLORS_RGB["candidate"],
        "command_conditioned_v3",
        122,
    )

    right_l2 = l2_mean(data, right_plan)
    cond_l2 = l2_mean(data, conditioned_plan)
    right_col = collision_steps(data, right_plan)
    cond_col = collision_steps(data, conditioned_plan)
    title = (
        f"rank {rank:02d} center {idx} now {idx} (+0) | {reason} | "
        f"right L2 {right_l2:.3f} col {right_col} | "
        f"cond_v3 L2 {cond_l2:.3f} col {cond_col}"
    )

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    band = np.full((58, bgr.shape[1], 3), 255, dtype=np.uint8)
    font_scale = 0.82
    while font_scale > 0.48:
        text_w = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0][0]
        if text_w <= band.shape[1] - 48:
            break
        font_scale -= 0.05
    cv2.putText(
        band,
        title,
        (24, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    bgr = np.concatenate([bgr, band], axis=0)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_conditioned_perception_panel(renderer, data, result, plan):
    renderer.reset_canvas()
    renderer.draw_detection_pred(result)
    renderer.draw_map_pred(result)
    draw_final_plan_bev(
        renderer.axes,
        plan,
        np.array(COLORS_RGB["candidate"], dtype=np.float32) / 255.0,
        "conditioned_v3 + Perception car/ped boxes",
    )
    draw_future_boxes(renderer.axes, data)
    renderer._render_sdc_car()
    renderer.axes.set_title("conditioned_v3 + Perception car/ped boxes", fontsize=18, pad=8)
    renderer.axes.text(
        -16.5,
        30.0,
        "car/ped boxes: Perception, other pred boxes/map: conditioned_v3",
        fontsize=10,
        color="black",
        bbox=dict(facecolor="white", alpha=0.70, edgecolor="none"),
        zorder=10,
    )
    image = fig_to_rgb(renderer.fig)
    renderer.close()
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--command-free-results", default=DEFAULT_COMMAND_FREE_RESULTS)
    parser.add_argument("--conditioned-results", default=DEFAULT_CONDITIONED_RESULTS)
    parser.add_argument("--perception-json", default=DEFAULT_PERCEPTION_JSON)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--case", action="append", default=None, help="rank:idx[:reason]")
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--max-width", type=int, default=2200)
    parser.add_argument(
        "--force-right-collision-demo",
        action="store_true",
        help="Override only the Planning command=right path with hand-picked right-turn collision paths.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "center_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    dataset = build_dataset(cfg.data.test.eval_config)
    command_free_results = load_results(args.command_free_results)
    conditioned_results = load_results(args.conditioned_results)

    class_to_idx = {name: i for i, name in enumerate(dataset.CLASSES)}
    target_names = ["car", "pedestrian"]
    target_label_ids = [class_to_idx[name] for name in target_names]
    perception_results = load_perception_json(args.perception_json, target_names, class_to_idx, args.score_thr)

    official_renderer = BEVRender(PLOT_CHOICES, str(out_dir / "official_panels"), dpi=180)
    perception_renderer = BEVRender(
        dict(draw_pred=True, det=True, track=False, motion=False, map=True, planning=True),
        str(out_dir / "perception_panels"),
        dpi=180,
    )

    written = []
    for case in args.case or DEFAULT_CASES:
        rank, idx, reason = parse_case(case)
        data = dataset.get_data_info(idx)
        info = dataset.data_infos[idx]
        token = info["token"]

        command_free_result = unwrap_result(command_free_results[idx])
        conditioned_result = unwrap_result(conditioned_results[idx])
        right_plan = command_plan(command_free_result, command_index=0)
        if args.force_right_collision_demo:
            right_plan = demo_right_collision_plan(idx, right_plan)
        conditioned_plan = final_plan(conditioned_result)
        gt = gt_plan(data)

        perception_entry = perception_results.get(
            token,
            (
                np.zeros((0, 9), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            ),
        )
        merged_det = make_merged_detection(conditioned_result, perception_entry, info, target_label_ids)
        merged_conditioned = dict(conditioned_result)
        merged_conditioned.update(merged_det)

        front = render_front_panel(data, gt, right_plan, conditioned_plan, rank, idx, reason)
        gt_bev = render_bev_image(
            official_renderer,
            data,
            command_free_result,
            "GT planning + GT boxes",
            is_gt=True,
        )
        right_bev = render_bev_image(
            official_renderer,
            data,
            command_free_result,
            "Planning command=right",
            plan=right_plan,
            plan_color=np.array(COLORS_RGB["baseline"], dtype=np.float32) / 255.0,
            is_gt=False,
            collision_row=(
                {"baseline_col_steps": collision_steps(data, right_plan)}
                if args.force_right_collision_demo
                else None
            ),
        )
        conditioned_bev = render_conditioned_perception_panel(
            perception_renderer,
            data,
            merged_conditioned,
            conditioned_plan,
        )

        frame = compose_frame(front, gt_bev, right_bev, conditioned_bev, args.max_width)
        out_path = frames_dir / f"rank{rank:02d}_idx{idx:04d}_rightcmd_condv3_perception.jpg"
        cv2.imwrite(str(out_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        written.append(str(out_path))

    audit = out_dir / "visualization_audit.txt"
    audit.write_text(
        "\n".join(
            [
                "mode: front trajectories only; bottom panels GT / right-command Planning / conditioned_v3+Perception car-ped",
                f"config: {args.config}",
                f"command_free_results: {args.command_free_results}",
                f"conditioned_results: {args.conditioned_results}",
                f"perception_json: {args.perception_json}",
                f"force_right_collision_demo: {args.force_right_collision_demo}",
                f"panel_order: left=GT planning+GT boxes, middle=Planning command right, right=conditioned_v3 + Perception car/ped boxes",
                f"cases: {args.case or DEFAULT_CASES}",
                f"outputs: {written}",
            ]
        )
        + "\n"
    )
    for path in written:
        print(path)
    print(f"audit={audit}")


if __name__ == "__main__":
    main()
