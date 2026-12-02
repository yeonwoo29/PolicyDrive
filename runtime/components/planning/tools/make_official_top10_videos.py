import argparse
import csv
import importlib
import io
import os
import shutil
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
DEFAULT_BASELINE = "work_dirs/planning_small_stage2/baseline0.090.pkl"

PLOT_CHOICES = dict(
    draw_pred=True,
    det=True,
    track=True,
    motion=True,
    map=True,
    planning=True,
)

COLORS_RGB = {
    "baseline": (230, 40, 40),
    "candidate": (20, 165, 230),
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
    parser.add_argument("--baseline-results", default=DEFAULT_BASELINE)
    parser.add_argument("--candidate-results", required=True)
    parser.add_argument("--selection-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--candidate-label", required=True)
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
            "yellow: hit fut_box, red: baseline metric ego box",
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
    image = draw_projected_plan(image, data, baseline_plan, COLORS_RGB["baseline"], "baseline final_planning", 82)
    image = draw_projected_plan(image, data, candidate_plan, COLORS_RGB["candidate"], f"{candidate_label} final_planning", 122)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    col_steps = ""
    if row.get("baseline_col_steps") and row.get("best_col_steps"):
        col_steps = f" | Bcol {row['baseline_col_steps']} -> Ocol {row['best_col_steps']}"
    title = (
        f"rank {rank:02d} center {center_idx} now {idx} ({idx - center_idx:+d}) | "
        f"{row['reason']} | dL2 {float(row['l2_delta']):+.3f}m | "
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
    print(f"loading baseline: {args.baseline_results}", flush=True)
    baseline_results = load_results(args.baseline_results)
    print(f"loading {args.candidate_label}: {args.candidate_results}", flush=True)
    candidate_results = load_results(args.candidate_results)
    selected = read_selection(args.selection_csv, args.topk)

    shutil.copy2(args.selection_csv, out_dir / "top10_summary.csv")
    src_metrics = Path(args.selection_csv).with_name("overall_metrics.txt")
    if src_metrics.exists():
        shutil.copy2(src_metrics, out_dir / "overall_metrics.txt")

    renderer = BEVRender(PLOT_CHOICES, str(out_dir / "official_panels"))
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

            front = render_front_panel(
                data,
                baseline_plan,
                candidate_plan,
                args.candidate_label,
                rank,
                center_idx,
                idx,
                row,
                highlight_front_collisions=args.highlight_front_collisions and idx == center_idx,
            )
            gt_bev = render_bev_image(renderer, data, candidate, "Official GT BEV + fut_boxes", is_gt=True)
            base_bev = render_bev_image(
                renderer,
                data,
                baseline,
                "Baseline pred BEV + final_planning",
                plan=baseline_plan,
                plan_color=np.array(COLORS_RGB["baseline"]) / 255.0,
                is_gt=False,
                collision_row=row if args.highlight_collisions and idx == center_idx else None,
            )
            cand_bev = render_bev_image(
                renderer,
                data,
                candidate,
                f"{args.candidate_label} pred BEV + final_planning",
                plan=candidate_plan,
                plan_color=np.array(COLORS_RGB["candidate"]) / 255.0,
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

    audit = out_dir / "visualization_audit.txt"
    audit.write_text(
        "\n".join(
            [
                f"candidate_label: {args.candidate_label}",
                f"baseline_results: {args.baseline_results}",
                f"candidate_results: {args.candidate_results}",
                f"selection_csv: {args.selection_csv}",
                "prediction_path_source: results[idx]['img_bbox']['final_planning'] for both baseline and candidate",
                "gt_path_source: dataset.get_data_info(idx)['gt_ego_fut_trajs']; shown only as green visual reference",
                "bev_official_methods: BEVRender.draw_detection_gt/pred, draw_motion_gt/pred, draw_map_gt/pred, draw_track_pred, _render_sdc_car",
                "bev_extra_overlay: fut_boxes from dataset.get_data_info(idx)['fut_boxes'], the same obstacle boxes used by obj_box_col metric",
                "note: BEVRender.draw_planning_pred is intentionally not used because it visualizes top-k planning_score trajectories; final_planning is overlaid directly to match evaluation.",
                f"highlight_collisions: {args.highlight_collisions}; when enabled, selected center-frame baseline BEV highlights metric ego footprint and intersecting fut_boxes.",
                f"highlight_front_collisions: {args.highlight_front_collisions}; when enabled, selected center-frame front camera highlights projected metric-hit fut_boxes.",
                f"window: +/-{args.window} same-scene frames, fps: {args.fps}",
            ]
        )
        + "\n"
    )
    print(f"wrote {audit}", flush=True)


if __name__ == "__main__":
    main()
