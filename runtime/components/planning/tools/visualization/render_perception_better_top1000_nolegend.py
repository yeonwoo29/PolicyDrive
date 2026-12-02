import argparse
import csv
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
from mmdet.datasets import build_dataset
from tqdm import tqdm

import sys

sys.path.append(".")

from tools.make_official_top10_videos import (
    COLORS_RGB,
    draw_final_plan_bev,
    fig_to_rgb,
    final_plan,
    gt_plan,
    load_config,
    load_front_image,
    load_results,
    project_plan_to_front,
)
from tools.visualization.bev_render import BEVRender
from tools.visualization.render_selected_rightcmd_conditioned_perception import (
    collision_steps,
    command_plan,
    l2_mean,
    unwrap_result,
)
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
    "work_dirs/0709_vis/results.pkl"
)
DEFAULT_CONDITIONED_RESULTS = (
    "/workspace/policydrive/Planning-Nusc_command_conditioned_v3/"
    "work_dirs/planning_small_stage2_command_conditioned_policy_gnn_l2first_v148_fixedmlp_eval/"
    "perception_better_all_conditioned_results.pkl"
)
DEFAULT_PERCEPTION_JSON = (
    "/workspace/multiview/Perception/work_dirs/"
    "perception-r50-nuimage-cbgs-kpaux-trackmem-best-fullval-score010/"
    "eval/formatted/pts_bbox/results_nusc.json"
)
DEFAULT_OUT_DIR = (
    "work_dirs/0709_vis/perception_better_all_rightcmd_condv3_nolegend"
)


def as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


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


def compose_frame(front, left_bev, middle_bev, right_bev, max_width):
    bev_h = 760
    left_bev = resize_to_height(left_bev, bev_h)
    middle_bev = resize_to_height(middle_bev, bev_h)
    right_bev = resize_to_height(right_bev, bev_h)
    bottom = np.concatenate([left_bev, middle_bev, right_bev], axis=1)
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
    return frame[: h - (h % 2), : w - (w % 2)]


def draw_projected_plan_plain(image, data, plan, color_rgb):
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
                cv2.line(out, prev, (x, y), color_bgr, 5, cv2.LINE_AA)
            prev = (x, y)
        else:
            prev = None
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def render_front_panel(data, gt, right_plan, conditioned_plan, row):
    image = load_front_image(data)
    image = draw_projected_plan_plain(image, data, gt, COLORS_RGB["gt"])
    image = draw_projected_plan_plain(image, data, right_plan, COLORS_RGB["baseline"])
    image = draw_projected_plan_plain(image, data, conditioned_plan, COLORS_RGB["candidate"])

    improvement = float(row["perception_better_m"])
    if math.isnan(improvement):
        metric_text = "no car/ped GT for BEV box metric"
    else:
        metric_text = (
            f"Perception better +{improvement:.3f}m "
            f"(DD {float(row['planning_mean_gt_center_dist_m']):.3f}, "
            f"Perception {float(row['perception_mean_gt_center_dist_m']):.3f})"
        )
    title = (
        f"rank {int(row['rank']):04d} idx {int(row['idx'])} | "
        f"{metric_text} | "
        f"right L2 {l2_mean(data, right_plan):.3f} col {collision_steps(data, right_plan)} | "
        f"cond_v3 L2 {l2_mean(data, conditioned_plan):.3f} col {collision_steps(data, conditioned_plan)}"
    )
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    band = np.full((58, bgr.shape[1], 3), 255, dtype=np.uint8)
    font_scale = 0.80
    while font_scale > 0.44:
        text_w = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0][0]
        if text_w <= band.shape[1] - 44:
            break
        font_scale -= 0.04
    cv2.putText(
        band,
        title,
        (22, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    bgr = np.concatenate([bgr, band], axis=0)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def filter_perception_topk(entry, topk):
    boxes, scores, labels = entry
    if topk <= 0 or len(scores) <= topk:
        return entry
    order = np.argsort(scores)[::-1][:topk]
    return boxes[order], scores[order], labels[order]


def render_gt_panel(renderer, data):
    renderer.reset_canvas()
    renderer.draw_detection_gt(data)
    renderer.draw_map_gt(data)
    draw_final_plan_bev(
        renderer.axes,
        gt_plan(data),
        np.array(COLORS_RGB["gt"], dtype=np.float32) / 255.0,
        "GT planning + GT boxes",
    )
    renderer._render_sdc_car()
    renderer.axes.set_title("GT planning + GT boxes", fontsize=16, pad=8)
    image = fig_to_rgb(renderer.fig)
    renderer.close()
    return image


def render_pred_panel(
    renderer,
    data,
    result,
    plan,
    title,
    color_rgb,
    map_source="pred",
    map_result=None,
):
    renderer.reset_canvas()
    renderer.draw_detection_pred(result)
    if map_source == "gt":
        renderer.draw_map_gt(data)
    elif map_source == "pred":
        renderer.draw_map_pred(result if map_result is None else map_result)
    draw_final_plan_bev(
        renderer.axes,
        plan,
        np.array(color_rgb, dtype=np.float32) / 255.0,
        title,
    )
    renderer._render_sdc_car()
    renderer.axes.set_title(title, fontsize=16, pad=8)
    image = fig_to_rgb(renderer.fig)
    renderer.close()
    return image


def read_rows(path, limit):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    rows.sort(key=lambda item: int(item["rank"]))
    return rows if limit <= 0 else rows[:limit]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--command-free-results", default=DEFAULT_COMMAND_FREE_RESULTS)
    parser.add_argument("--conditioned-results", default=DEFAULT_CONDITIONED_RESULTS)
    parser.add_argument("--perception-json", default=DEFAULT_PERCEPTION_JSON)
    parser.add_argument("--selection-csv", required=True)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=0, help="0 or negative means all rows.")
    parser.add_argument("--start-rank", type=int, default=1)
    parser.add_argument(
        "--idx",
        action="append",
        type=int,
        default=None,
        help="Render only the requested dataset index. May be repeated.",
    )
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--topk-perception-boxes", type=int, default=10)
    parser.add_argument("--max-width", type=int, default=2200)
    parser.add_argument("--bev-dpi", type=int, default=120)
    parser.add_argument(
        "--panel-order",
        choices=("planning-perception-gt", "gt-planning-perception"),
        default="planning-perception-gt",
    )
    parser.add_argument(
        "--swap-planning-perception-egos",
        action="store_true",
        help="Swap only the ego planning trajectories in the Planning and Perception-box panels.",
    )
    parser.add_argument(
        "--perception-panel-map-source",
        choices=("planning", "conditioned"),
        default="planning",
        help="Map prediction used behind the Perception car/ped boxes.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    dataset = build_dataset(cfg.data.test.eval_config)
    command_free_results = load_results(args.command_free_results)
    conditioned_results = load_results(args.conditioned_results)

    class_to_idx = {name: i for i, name in enumerate(dataset.CLASSES)}
    target_label_ids = [class_to_idx["car"], class_to_idx["pedestrian"]]
    perception_results = load_perception_json(
        args.perception_json, ["car", "pedestrian"], class_to_idx, args.score_thr
    )

    choices = dict(draw_pred=True, det=True, track=False, motion=False, map=True, planning=True)
    gt_renderer = BEVRender(choices, str(out_dir / "gt_panels"), dpi=args.bev_dpi)
    right_renderer = BEVRender(choices, str(out_dir / "right_panels"), dpi=args.bev_dpi)
    cond_renderer = BEVRender(choices, str(out_dir / "conditioned_perception_panels"), dpi=args.bev_dpi)

    rows = [
        row for row in read_rows(args.selection_csv, args.limit)
        if int(row["rank"]) >= args.start_rank
    ]
    if args.idx:
        selected_indices = set(args.idx)
        rows = [row for row in rows if int(row["idx"]) in selected_indices]
    written = []
    for row in tqdm(rows):
        idx = int(row["idx"])
        data = dataset.get_data_info(idx)
        info = dataset.data_infos[idx]
        command_free_result = unwrap_result(command_free_results[idx])
        conditioned_result = unwrap_result(conditioned_results[idx])

        right_plan = command_plan(command_free_result, command_index=0)
        conditioned_plan = final_plan(conditioned_result)
        perception_entry = perception_results.get(
            info["token"],
            (
                np.zeros((0, 9), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            ),
        )
        perception_entry = filter_perception_topk(perception_entry, args.topk_perception_boxes)
        merged_det = make_merged_detection(
            conditioned_result, perception_entry, info, target_label_ids
        )
        merged_conditioned = dict(conditioned_result)
        merged_conditioned.update(merged_det)

        front = render_front_panel(
            data,
            gt_plan(data),
            right_plan,
            conditioned_plan,
            row,
        )
        gt_bev = render_gt_panel(gt_renderer, data)
        if args.swap_planning_perception_egos:
            right_panel_plan = conditioned_plan
            right_panel_color = COLORS_RGB["candidate"]
            right_panel_title = "Planning boxes/map + conditioned_v3 ego"
            conditioned_panel_plan = right_plan
            conditioned_panel_color = COLORS_RGB["baseline"]
            conditioned_panel_title = "Perception boxes + Planning ego"
        else:
            right_panel_plan = right_plan
            right_panel_color = COLORS_RGB["baseline"]
            right_panel_title = "Planning command=right"
            conditioned_panel_plan = conditioned_plan
            conditioned_panel_color = COLORS_RGB["candidate"]
            conditioned_panel_title = "conditioned_v3 + Perception boxes"
        right_bev = render_pred_panel(
            right_renderer,
            data,
            command_free_result,
            right_panel_plan,
            right_panel_title,
            right_panel_color,
        )
        cond_bev = render_pred_panel(
            cond_renderer,
            data,
            merged_conditioned,
            conditioned_panel_plan,
            conditioned_panel_title,
            conditioned_panel_color,
            map_source="pred",
            map_result=(
                command_free_result
                if args.perception_panel_map_source == "planning"
                else conditioned_result
            ),
        )
        if args.panel_order == "gt-planning-perception":
            panels = (gt_bev, right_bev, cond_bev)
        else:
            panels = (right_bev, cond_bev, gt_bev)
        frame = compose_frame(front, *panels, args.max_width)
        suffix = "_ego_swapped" if args.swap_planning_perception_egos else ""
        out_path = frames_dir / f"rank{int(row['rank']):04d}_idx{idx:04d}{suffix}.jpg"
        cv2.imwrite(str(out_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        written.append(str(out_path))

    if args.swap_planning_perception_egos:
        planning_panel_ego = "conditioned_v3 ego planning"
        perception_panel_ego = "Planning command=right ego planning"
    else:
        planning_panel_ego = "Planning command=right ego planning"
        perception_panel_ego = "conditioned_v3 ego planning"
    if args.panel_order == "gt-planning-perception":
        panel_order_text = "left=GT, middle=Planning, right=Perception boxes"
    else:
        panel_order_text = "left=Planning, middle=Perception boxes, right=GT"

    (out_dir / "color_legend.txt").write_text(
        "\n".join(
            [
                "front camera trajectory colors:",
                "green = GT ego planning",
                "red = Planning original best, command forced to right branch",
                "blue = Planning-Nusc_command_conditioned_v3 original non-mamba result",
                "",
                f"bottom panel order: {panel_order_text}",
                f"Planning boxes/map panel ego: {planning_panel_ego}",
                f"Perception top-10 car/ped boxes + {args.perception_panel_map_source} map panel ego: {perception_panel_ego}",
                "GT panel: GT planning + GT boxes",
                "",
                "BEV agent future trajectories are intentionally not drawn.",
            ]
        )
        + "\n"
    )
    (out_dir / "visualization_audit.txt").write_text(
        "\n".join(
            [
                "mode: all ranked Perception-vs-Planning car/ped BEV detection cases",
                f"config: {args.config}",
                f"command_free_results: {args.command_free_results}",
                f"conditioned_results: {args.conditioned_results}",
                f"perception_json: {args.perception_json}",
                f"selection_csv: {args.selection_csv}",
                f"selected_indices: {args.idx}",
                f"score_thr: {args.score_thr}",
                f"topk_perception_boxes: {args.topk_perception_boxes}",
                f"perception_panel_map_source: {args.perception_panel_map_source}_pred_map",
                f"panel_order: {args.panel_order}",
                f"swap_planning_perception_egos: {args.swap_planning_perception_egos}",
                "front_legend: disabled",
                "bev_agent_future_trajectories: disabled",
                f"num_written: {len(written)}",
            ]
        )
        + "\n"
    )
    print(f"wrote {len(written)} frames to {frames_dir}")
    print(f"legend={out_dir / 'color_legend.txt'}")


if __name__ == "__main__":
    main()
