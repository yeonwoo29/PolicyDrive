import argparse
import csv
import importlib
import io
import os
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
from tqdm import tqdm


DEFAULT_CONFIG = "projects/configs/planning_configs/planning_small_stage2.py"
DEFAULT_BASELINE = "work_dirs/planning_small_stage2/baseline0.090.pkl"
DEFAULT_BEST = (
    "work_dirs/planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_tune/"
    "eval_iter1200_full_prior3p0/results.pkl"
)
DEFAULT_OUT_DIR = "outputs/l2first_top_videos"


# Keep defaults relative to the E-drive Planning repo when launched from its root.
def parse_args():
    parser = argparse.ArgumentParser(
        description="Select top baseline-vs-l2first planning improvements and render comparison videos."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--baseline-results", default=DEFAULT_BASELINE)
    parser.add_argument("--best-results", default=DEFAULT_BEST)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--candidate-label", default="L2first best")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--window", type=int, default=3, help="Frames before/after the selected sample.")
    parser.add_argument("--fps", type=float, default=2.0)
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


def to_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().float()
    return torch.as_tensor(value).float()


def get_final_plan(result):
    final = result["img_bbox"]["final_planning"]
    final = to_tensor(final)
    if final.ndim == 3:
        final = final.squeeze(0)
    return final[:6, :2]


def fut_boxes_for_metric(data_info):
    wrapped = []
    for boxes in data_info["fut_boxes"][:6]:
        wrapped.append([to_tensor(boxes)])
    return wrapped


def compute_sample_metrics(metric, pred, gt, mask, fut_boxes):
    l2_steps = metric.compute_L2(
        pred.unsqueeze(0),
        gt.unsqueeze(0),
        mask.unsqueeze(0),
    ).squeeze(0)
    denom = torch.arange(1, metric.n_future + 1, dtype=torch.float32)
    l2_cum = torch.cumsum(l2_steps, dim=0) / denom
    l2_metric = l2_cum[[1, 3, 5]].mean()

    pred_for_col = pred.unsqueeze(0).clone()
    gt_for_col = gt.unsqueeze(0).clone()
    pred_for_col[..., 0] = -pred_for_col[..., 0]
    gt_for_col[..., 0] = -gt_for_col[..., 0]
    _, box_col = metric.evaluate_coll(pred_for_col, gt_for_col, fut_boxes)
    col_steps = box_col.float().cpu()
    col_cum = torch.cumsum(col_steps, dim=0) / denom
    col_metric = col_cum[[1, 3, 5]].mean()

    return {
        "l2_steps": l2_steps.cpu(),
        "l2": float(l2_metric),
        "col_steps": col_steps.bool(),
        "col": float(col_metric),
        "col_any": bool(col_steps.bool().any()),
    }


def overall_metric(rows, prefix):
    if not rows:
        return {}
    l2_steps = torch.stack([row[f"{prefix}_l2_steps"] for row in rows]).mean(dim=0)
    col_steps = torch.stack([row[f"{prefix}_col_steps"].float() for row in rows]).mean(dim=0)
    denom = torch.arange(1, 7, dtype=torch.float32)
    l2_cum = torch.cumsum(l2_steps, dim=0) / denom
    col_cum = torch.cumsum(col_steps, dim=0) / denom
    return {
        "obj_box_col": float(col_cum[[1, 3, 5]].mean() * 100.0),
        "L2": float(l2_cum[[1, 3, 5]].mean()),
    }


def command_name(data_info):
    names = ["left", "straight", "right"]
    cmd = int(np.asarray(data_info["gt_ego_fut_cmd"]).argmax())
    return names[cmd] if cmd < len(names) else str(cmd)


def build_rows(dataset, baseline_results, best_results):
    from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric

    metric = PlanningMetric()
    rows = []
    for idx in tqdm(range(len(dataset)), desc="scoring samples"):
        data_info = dataset.get_data_info(idx)
        mask_1d = to_tensor(data_info["gt_ego_fut_masks"][:6])
        if not bool(mask_1d.all()):
            continue
        gt_offsets = to_tensor(data_info["gt_ego_fut_trajs"][:6, :2])
        gt = gt_offsets.cumsum(dim=0)
        mask = mask_1d.unsqueeze(-1).repeat(1, 2)
        fut_boxes = fut_boxes_for_metric(data_info)

        baseline_pred = get_final_plan(baseline_results[idx])
        best_pred = get_final_plan(best_results[idx])
        baseline = compute_sample_metrics(metric, baseline_pred, gt, mask, fut_boxes)
        best = compute_sample_metrics(metric, best_pred, gt, mask, fut_boxes)

        info = dataset.data_infos[idx]
        l2_delta = baseline["l2"] - best["l2"]
        col_delta = baseline["col"] - best["col"]
        avoided_collision = baseline["col_any"] and not best["col_any"]
        score = (100.0 if avoided_collision else 0.0) + max(0.0, col_delta) * 10.0 + l2_delta
        reason = "collision_avoided" if avoided_collision else "l2_improved"
        rows.append(
            {
                "idx": idx,
                "token": info.get("token", data_info.get("token", "")),
                "scene_token": info.get("scene_token", ""),
                "command": command_name(data_info),
                "reason": reason,
                "score": score,
                "l2_delta": l2_delta,
                "col_delta": col_delta,
                "baseline_l2": baseline["l2"],
                "best_l2": best["l2"],
                "baseline_col": baseline["col"],
                "best_col": best["col"],
                "baseline_col_any": baseline["col_any"],
                "best_col_any": best["col_any"],
                "baseline_l2_steps": baseline["l2_steps"],
                "best_l2_steps": best["l2_steps"],
                "baseline_col_steps": baseline["col_steps"],
                "best_col_steps": best["col_steps"],
            }
        )
    return rows


def select_topk(rows, topk):
    improved = [row for row in rows if row["l2_delta"] > 0 or row["col_delta"] > 0]
    improved.sort(key=lambda r: (r["score"], r["l2_delta"]), reverse=True)
    return improved[:topk]


def same_scene_window(dataset, center_idx, radius):
    center_scene = dataset.data_infos[center_idx].get("scene_token")
    start = max(0, center_idx - radius)
    end = min(len(dataset), center_idx + radius + 1)
    return [
        idx
        for idx in range(start, end)
        if dataset.data_infos[idx].get("scene_token") == center_scene
    ]


def read_front_image(data_info, max_width=960):
    path = data_info["img_filename"][0]
    image = cv2.imread(path)
    if image is None:
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        cv2.putText(image, f"missing image: {path}", (30, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    if w > max_width:
        new_h = int(h * (max_width / w))
        image = cv2.resize(image, (max_width, new_h), interpolation=cv2.INTER_AREA)
    return image


def draw_ego(ax):
    width = 1.85
    length = 4.084
    rect = plt.Rectangle(
        (-width / 2.0, -length / 2.0),
        width,
        length,
        linewidth=1.5,
        edgecolor="black",
        facecolor="#d9d9d9",
        zorder=4,
    )
    ax.add_patch(rect)
    ax.arrow(0, 0, 0, 3.0, width=0.08, head_width=0.7, head_length=0.9, color="black", zorder=5)


def draw_traj(ax, traj, color, label, linewidth=2.5, marker="o"):
    points = np.concatenate([np.zeros((1, 2), dtype=np.float32), traj], axis=0)
    ax.plot(points[:, 0], points[:, 1], color=color, linewidth=linewidth, label=label)
    ax.scatter(points[1:, 0], points[1:, 1], color=color, s=22, marker=marker, zorder=6)


def render_bev_panel(ax, title, pred, gt, metrics, highlight):
    draw_ego(ax)
    draw_traj(ax, gt, "#2e8b57", "GT", linewidth=2.4, marker="o")
    draw_traj(ax, pred, "#d04a3a", "Pred", linewidth=2.4, marker="s")
    ax.set_title(title, fontsize=11, fontweight="bold" if highlight else "normal")
    ax.set_xlim(-18, 18)
    ax.set_ylim(-6, 55)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#d0d0d0", linewidth=0.5, alpha=0.6)
    ax.set_xlabel("lateral x (m)")
    ax.set_ylabel("forward y (m)")
    ax.text(
        0.02,
        0.98,
        f"L2 {metrics['l2']:.3f} | col {metrics['col'] * 100:.3f}%",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.85),
    )
    ax.legend(loc="lower right", fontsize=8)


def figure_to_rgb(fig):
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    return frame.reshape(height, width, 3)


def metrics_for_frame(dataset, baseline_results, best_results, idx):
    from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric

    data_info = dataset.get_data_info(idx)
    mask_1d = to_tensor(data_info["gt_ego_fut_masks"][:6])
    gt = to_tensor(data_info["gt_ego_fut_trajs"][:6, :2]).cumsum(dim=0)
    mask = mask_1d.unsqueeze(-1).repeat(1, 2)
    fut_boxes = fut_boxes_for_metric(data_info)
    metric = PlanningMetric()
    baseline_pred = get_final_plan(baseline_results[idx])
    best_pred = get_final_plan(best_results[idx])
    baseline = compute_sample_metrics(metric, baseline_pred, gt, mask, fut_boxes)
    best = compute_sample_metrics(metric, best_pred, gt, mask, fut_boxes)
    return data_info, gt.numpy(), baseline_pred.numpy(), best_pred.numpy(), baseline, best


def render_frame(dataset, baseline_results, best_results, idx, center_idx, rank, selected_row, candidate_label):
    data_info, gt, baseline_pred, best_pred, baseline, best = metrics_for_frame(
        dataset, baseline_results, best_results, idx
    )
    image = read_front_image(data_info)
    is_center = idx == center_idx
    frame_label = "selected" if is_center else f"{idx - center_idx:+d} frame"

    fig = plt.figure(figsize=(13.6, 9.0), dpi=100)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.25], hspace=0.28, wspace=0.16)
    ax_img = fig.add_subplot(grid[0, :])
    ax_base = fig.add_subplot(grid[1, 0])
    ax_best = fig.add_subplot(grid[1, 1])

    ax_img.imshow(image)
    ax_img.axis("off")
    ax_img.set_title(
        (
            f"rank {rank:02d} | idx {center_idx} | now {idx} ({frame_label}) | "
            f"{selected_row['reason']} | dL2 {selected_row['l2_delta']:+.3f}m | "
            f"dCol {selected_row['col_delta'] * 100:+.3f}%"
        ),
        fontsize=12,
        fontweight="bold" if is_center else "normal",
    )

    render_bev_panel(ax_base, "Baseline", baseline_pred, gt, baseline, is_center)
    render_bev_panel(ax_best, candidate_label, best_pred, gt, best, is_center)
    fig.tight_layout()
    frame = figure_to_rgb(fig)
    plt.close(fig)
    return frame


def write_video(frames, out_path, fps):
    if not frames:
        return
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def write_summary(out_dir, selected, overall_baseline, overall_best, candidate_label):
    out_dir = Path(out_dir)
    csv_path = out_dir / "top10_summary.csv"
    fieldnames = [
        "rank",
        "idx",
        "token",
        "scene_token",
        "command",
        "reason",
        "baseline_l2",
        "best_l2",
        "l2_delta",
        "baseline_col_percent",
        "best_col_percent",
        "col_delta_percent",
        "baseline_col_any",
        "best_col_any",
        "score",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(selected, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "idx": row["idx"],
                    "token": row["token"],
                    "scene_token": row["scene_token"],
                    "command": row["command"],
                    "reason": row["reason"],
                    "baseline_l2": f"{row['baseline_l2']:.6f}",
                    "best_l2": f"{row['best_l2']:.6f}",
                    "l2_delta": f"{row['l2_delta']:.6f}",
                    "baseline_col_percent": f"{row['baseline_col'] * 100:.6f}",
                    "best_col_percent": f"{row['best_col'] * 100:.6f}",
                    "col_delta_percent": f"{row['col_delta'] * 100:.6f}",
                    "baseline_col_any": row["baseline_col_any"],
                    "best_col_any": row["best_col_any"],
                    "score": f"{row['score']:.6f}",
                }
            )

    metrics_path = out_dir / "overall_metrics.txt"
    metrics_path.write_text(
        (
            "baseline: "
            f"obj_box_col={overall_baseline['obj_box_col']:.3f}% "
            f"L2={overall_baseline['L2']:.4f}\n"
            f"{candidate_label}: "
            f"obj_box_col={overall_best['obj_box_col']:.3f}% "
            f"L2={overall_best['L2']:.4f}\n"
        )
    )
    return csv_path, metrics_path


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    videos_dir = out_dir / "videos"
    frames_dir = out_dir / "center_frames"
    videos_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    dataset = build_dataset(cfg.data.test.eval_config)

    print(f"loading baseline: {args.baseline_results}", flush=True)
    baseline_results = load_results(args.baseline_results)
    print(f"loading {args.candidate_label}: {args.best_results}", flush=True)
    best_results = load_results(args.best_results)
    if len(baseline_results) != len(best_results) or len(best_results) != len(dataset):
        raise RuntimeError(
            f"length mismatch: dataset={len(dataset)}, baseline={len(baseline_results)}, best={len(best_results)}"
        )

    rows = build_rows(dataset, baseline_results, best_results)
    overall_baseline = overall_metric(rows, "baseline")
    overall_best = overall_metric(rows, "best")
    print(
        "overall baseline "
        f"obj_box_col={overall_baseline['obj_box_col']:.3f}% L2={overall_baseline['L2']:.4f}",
        flush=True,
    )
    print(
        f"overall {args.candidate_label} "
        f"obj_box_col={overall_best['obj_box_col']:.3f}% L2={overall_best['L2']:.4f}",
        flush=True,
    )

    selected = select_topk(rows, args.topk)
    csv_path, metrics_path = write_summary(
        out_dir, selected, overall_baseline, overall_best, args.candidate_label
    )
    print(f"wrote {csv_path}", flush=True)
    print(f"wrote {metrics_path}", flush=True)

    for rank, row in enumerate(selected, start=1):
        center_idx = row["idx"]
        window_indices = same_scene_window(dataset, center_idx, args.window)
        frames = []
        for frame_idx in tqdm(window_indices, desc=f"render rank {rank:02d} idx {center_idx}"):
            frame = render_frame(
                dataset,
                baseline_results,
                best_results,
                frame_idx,
                center_idx,
                rank,
                row,
                args.candidate_label,
            )
            frames.append(frame)
            if frame_idx == center_idx:
                center_path = frames_dir / f"rank{rank:02d}_idx{center_idx:04d}.jpg"
                cv2.imwrite(str(center_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        reason = row["reason"]
        out_path = videos_dir / f"rank{rank:02d}_idx{center_idx:04d}_{reason}.mp4"
        write_video(frames, out_path, args.fps)
        print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
