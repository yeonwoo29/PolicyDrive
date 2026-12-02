import argparse
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import mmcv
import numpy as np
import torch

import sys
sys.path.append(".")

from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners
from tools.make_official_top10_videos import (
    COLORS_RGB,
    PLOT_CHOICES,
    compose_frame,
    draw_projected_plan,
    final_plan,
    fig_to_rgb,
    gt_plan,
    load_config,
    load_front_image,
    load_results,
    project_lidar_points_to_front,
    render_bev_image,
)
from tools.visualization.bev_render import BEVRender
from tools.visualization.visualize_perception_car_person_bev import (
    load_perception_json,
    make_merged_detection,
)
from mmdet.datasets import build_dataset


DEFAULT_CONFIG = (
    "projects/configs/planning_configs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_"
    "shape_pen10_seed0_h128_y005_res01_evalfix2.py"
)
DEFAULT_BEST_RESULTS = (
    "work_dirs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_"
    "shape_pen10_seed0_h128_y005_res01_evalfix2/results.pkl"
)
DEFAULT_PERCEPTION_JSON = (
    "/workspace/multiview/Perception/work_dirs/"
    "perception-r50-nuimage-cbgs-kpaux-trackmem-best-fullval-score010/"
    "eval/formatted/pts_bbox/results_nusc.json"
)
DEFAULT_OUT_DIR = (
    "work_dirs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_"
    "shape_pen10_seed0_h128_y005_res01_evalfix2/"
    "selected_perception_car_person_topcase"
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


def as_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return torch.as_tensor(value)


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


def render_front_boxes(image, data, merged_det, class_names, target_label_ids, score_thr):
    boxes = as_tensor(merged_det["boxes_3d"]).float().numpy()
    scores = as_tensor(merged_det["scores_3d"]).float().numpy()
    labels = as_tensor(merged_det["labels_3d"]).long().numpy()
    if len(boxes) == 0:
        return image

    corners = box3d_to_corners(torch.as_tensor(boxes).float())
    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    h, w = out.shape[:2]
    for box_corners, score, label in zip(corners, scores, labels):
        if int(label) not in target_label_ids or float(score) < score_thr:
            continue
        uv, in_front = project_lidar_points_to_front(data, box_corners)
        visible = uv[in_front]
        if len(visible) == 0:
            continue
        x1 = max(0, int(np.floor(visible[:, 0].min())))
        y1 = max(0, int(np.floor(visible[:, 1].min())))
        x2 = min(w - 1, int(np.ceil(visible[:, 0].max())))
        y2 = min(h - 1, int(np.ceil(visible[:, 1].max())))
        if x2 <= 0 or y2 <= 0 or x1 >= w - 1 or y1 >= h - 1:
            continue
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 210, 255), 4, cv2.LINE_AA)
        name = class_names[int(label)]
        cv2.putText(
            out,
            f"Perception {name} {score:.2f}",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def render_front_panel(data, plan, merged_det, class_names, target_label_ids, rank, idx, reason, score_thr):
    image = load_front_image(data)
    image = render_front_boxes(image, data, merged_det, class_names, target_label_ids, score_thr)
    image = draw_projected_plan(image, data, gt_plan(data), COLORS_RGB["gt"], "GT", 42)
    image = draw_projected_plan(
        image,
        data,
        plan,
        COLORS_RGB["candidate"],
        "original best final_planning",
        82,
    )
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    l2 = l2_mean(data, plan)
    title = (
        f"rank {rank:02d} center {idx} now {idx} (+0) | {reason} | "
        f"original best, Perception car/ped boxes | L2 {l2:.3f}m"
    )
    cv2.rectangle(bgr, (0, bgr.shape[0] - 54), (bgr.shape[1], bgr.shape[0]), (255, 255, 255), -1)
    font_scale = 0.82
    while font_scale > 0.52:
        text_w = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0][0]
        if text_w <= bgr.shape[1] - 48:
            break
        font_scale -= 0.05
    cv2.putText(
        bgr,
        title,
        (24, bgr.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_perception_panel(renderer, data, result, plan, title, plan_color):
    renderer.reset_canvas()
    renderer.draw_detection_pred(result)
    renderer.draw_map_pred(result)
    if plan is not None:
        from tools.make_official_top10_videos import draw_final_plan_bev, draw_future_boxes

        draw_final_plan_bev(renderer.axes, plan, plan_color, title)
        draw_future_boxes(renderer.axes, data)
    renderer._render_sdc_car()
    renderer.axes.set_title(title, fontsize=18, pad=8)
    renderer.axes.text(
        -16.5,
        30.0,
        "car/ped boxes: Perception, other pred boxes: original best",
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
    parser.add_argument("--best-results", default=DEFAULT_BEST_RESULTS)
    parser.add_argument("--perception-json", default=DEFAULT_PERCEPTION_JSON)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--case", action="append", default=None, help="rank:idx[:reason]")
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--max-width", type=int, default=2200)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "center_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    dataset = build_dataset(cfg.data.test.eval_config)
    results = load_results(args.best_results)

    class_to_idx = {name: i for i, name in enumerate(dataset.CLASSES)}
    target_names = ["car", "pedestrian"]
    target_label_ids = [class_to_idx[name] for name in target_names]
    perception_results = load_perception_json(
        args.perception_json, target_names, class_to_idx, args.score_thr
    )

    official_renderer = BEVRender(PLOT_CHOICES, str(out_dir / "official_panels"), dpi=180)
    perception_choices = dict(draw_pred=True, det=True, track=False, motion=False, map=True, planning=True)
    perception_renderer = BEVRender(perception_choices, str(out_dir / "perception_panels"), dpi=180)

    written = []
    for case in args.case or DEFAULT_CASES:
        rank, idx, reason = parse_case(case)
        data = dataset.get_data_info(idx)
        info = dataset.data_infos[idx]
        token = info["token"]
        result = results[idx]["img_bbox"] if "img_bbox" in results[idx] else results[idx]
        plan = final_plan(result)

        perception_entry = perception_results.get(
            token,
            (
                np.zeros((0, 9), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            ),
        )
        merged_det = make_merged_detection(result, perception_entry, info, target_label_ids)
        merged_result = dict(result)
        merged_result.update(merged_det)

        front = render_front_panel(
            data,
            plan,
            merged_det,
            dataset.CLASSES,
            set(target_label_ids),
            rank,
            idx,
            reason,
            args.score_thr,
        )
        gt_bev = render_bev_image(
            official_renderer,
            data,
            result,
            "Official GT BEV + fut_boxes",
            is_gt=True,
        )
        original_bev = render_bev_image(
            official_renderer,
            data,
            result,
            "Original best pred BEV + final_planning",
            plan=plan,
            plan_color=np.array(COLORS_RGB["baseline"]) / 255.0,
            is_gt=False,
        )
        perception_bev = render_perception_panel(
            perception_renderer,
            data,
            merged_result,
            plan,
            "Original best + Perception car/ped boxes",
            np.array(COLORS_RGB["candidate"]) / 255.0,
        )

        frame = compose_frame(front, gt_bev, original_bev, perception_bev, args.max_width)
        out_path = frames_dir / f"rank{rank:02d}_idx{idx:04d}_perception_car_ped.jpg"
        cv2.imwrite(str(out_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        written.append(str(out_path))

    audit = out_dir / "visualization_audit.txt"
    audit.write_text(
        "\n".join(
            [
                "mode: original best results with Perception car/pedestrian detection boxes",
                f"config: {args.config}",
                f"best_results: {args.best_results}",
                f"perception_json: {args.perception_json}",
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
