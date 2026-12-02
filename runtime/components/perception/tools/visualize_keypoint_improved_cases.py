#!/usr/bin/env python3
"""Find and visualize validation cases improved by keypoint-aux predictions."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mmcv
import numpy as np
import torch
from mmcv.runner import load_checkpoint
from PIL import Image, ImageDraw, ImageFont

from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

from visualize_kpaux_depth_compare import (
    CAM_NAMES,
    batch_img_inputs,
    configure_kp_dataset,
    count_aux_tokens,
    enable_safe_inverse_fallback,
    expected_depth,
    extract_aux_heatmap,
    load_cfg,
    save_visualization,
    to_device,
    unwrap_single_aug,
)


CLASS_NAMES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
CLASS_RANGE = {
    "car": 50.0,
    "truck": 50.0,
    "bus": 50.0,
    "trailer": 50.0,
    "construction_vehicle": 50.0,
    "pedestrian": 40.0,
    "motorcycle": 40.0,
    "bicycle": 40.0,
    "traffic_cone": 30.0,
    "barrier": 30.0,
}
GT_COLOR = "#2e9d51"
BASE_COLOR = "#d9480f"
KP_COLOR = "#1864ab"
GRID_COLOR = "#d6d9de"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-results",
        default="work_dirs/perception-r50-nuimage-cbgs/eval_20260507/results/pts_bbox/results_nusc.json",
    )
    parser.add_argument(
        "--kp-results",
        default=(
            "work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-slightstrong-score010-valsmoke500/"
            "eval_full/formatted/pts_bbox/results_nusc.json"
        ),
    )
    parser.add_argument("--ann-file", default="/data/nuscene/perception-nuscenes_infos_val.pkl")
    parser.add_argument("--baseline-config", default="configs/perception/perception-r50-nuimage-cbgs.py")
    parser.add_argument("--baseline-checkpoint", default="work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth")
    parser.add_argument(
        "--kp-config",
        default="configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-slightstrong.py",
    )
    parser.add_argument(
        "--kp-checkpoint",
        default=(
            "work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-slightstrong-score010-valsmoke500/"
            "shard_029/epoch_1_ema.pth"
        ),
    )
    parser.add_argument(
        "--aux-cache-root",
        default="work_dirs/perception-r50-nuimage-cbgs-kpaux-trackmem-best-fullval-score010/aux_cache",
    )
    parser.add_argument("--aux-score-thresh", type=float, default=0.10)
    parser.add_argument(
        "--out-dir",
        default="work_dirs/keypoint_improved_case_visualizations/slightstrong_vs_baseline",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--score-thr", type=float, default=0.20)
    parser.add_argument("--match-dist", type=float, default=2.0)
    parser.add_argument("--bev-range", type=float, default=55.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-depth", action="store_true")
    return parser.parse_args()


def load_infos(path: str | Path):
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    return data["infos"] if isinstance(data, dict) and "infos" in data else data


def load_results(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["results"]


def quat_to_rotmat(quat) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def transforms(info):
    lidar2ego_r = quat_to_rotmat(info["lidar2ego_rotation"])
    ego2global_r = quat_to_rotmat(info["ego2global_rotation"])
    lidar2ego_t = np.asarray(info["lidar2ego_translation"], dtype=np.float64)
    ego2global_t = np.asarray(info["ego2global_translation"], dtype=np.float64)
    return lidar2ego_r, lidar2ego_t, ego2global_r, ego2global_t


def lidar_to_global(points: np.ndarray, info) -> np.ndarray:
    lidar2ego_r, lidar2ego_t, ego2global_r, ego2global_t = transforms(info)
    points = np.asarray(points, dtype=np.float64)
    ego = points @ lidar2ego_r.T + lidar2ego_t
    return ego @ ego2global_r.T + ego2global_t


def global_to_lidar(points: np.ndarray, info) -> np.ndarray:
    lidar2ego_r, lidar2ego_t, ego2global_r, ego2global_t = transforms(info)
    points = np.asarray(points, dtype=np.float64)
    ego = (points - ego2global_t) @ ego2global_r
    return (ego - lidar2ego_t) @ lidar2ego_r


def gt_objects(info):
    boxes, labels = info["ann_infos"]
    objects = []
    for gt_idx, (box, label) in enumerate(zip(boxes, labels)):
        name = CLASS_NAMES[int(label)]
        center_lidar = np.asarray(box[:3], dtype=np.float64)
        max_range = CLASS_RANGE.get(name, 50.0)
        if np.linalg.norm(center_lidar[:2]) > max_range:
            continue
        objects.append(
            {
                "idx": gt_idx,
                "name": name,
                "box": np.asarray(box, dtype=np.float64),
                "center_lidar": center_lidar,
                "center_global": lidar_to_global(center_lidar[None, :], info)[0],
            }
        )
    return objects


def pred_objects(info, detections, score_thr: float):
    objects = []
    for pred_idx, det in enumerate(detections):
        score = float(det["detection_score"])
        name = det["detection_name"]
        if score < score_thr or name not in CLASS_RANGE:
            continue
        center_global = np.asarray(det["translation"], dtype=np.float64)
        center_lidar = global_to_lidar(center_global[None, :], info)[0]
        if np.linalg.norm(center_lidar[:2]) > CLASS_RANGE[name]:
            continue
        objects.append(
            {
                "idx": pred_idx,
                "name": name,
                "score": score,
                "det": det,
                "center_global": center_global,
                "center_lidar": center_lidar,
            }
        )
    return objects


def greedy_match(gts, preds, match_dist: float):
    candidates = []
    for gi, gt in enumerate(gts):
        for pi, pred in enumerate(preds):
            if gt["name"] != pred["name"]:
                continue
            dist = float(np.linalg.norm(gt["center_global"][:2] - pred["center_global"][:2]))
            if dist <= match_dist:
                candidates.append((dist, gi, pi))
    candidates.sort(key=lambda item: item[0])
    used_gt = set()
    used_pred = set()
    matches = []
    for dist, gi, pi in candidates:
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matches.append({"gt": gts[gi], "pred": preds[pi], "dist": dist})
    return matches


def summarize_sample(index: int, info, baseline_dets, kp_dets, score_thr: float, match_dist: float):
    gts = gt_objects(info)
    base_preds = pred_objects(info, baseline_dets, score_thr)
    kp_preds = pred_objects(info, kp_dets, score_thr)
    base_matches = greedy_match(gts, base_preds, match_dist)
    kp_matches = greedy_match(gts, kp_preds, match_dist)

    base_gt_ids = {m["gt"]["idx"] for m in base_matches}
    kp_gt_ids = {m["gt"]["idx"] for m in kp_matches}
    recovered_gt_ids = sorted(kp_gt_ids - base_gt_ids)
    lost_gt_ids = sorted(base_gt_ids - kp_gt_ids)
    base_mean = float(np.mean([m["dist"] for m in base_matches])) if base_matches else math.inf
    kp_mean = float(np.mean([m["dist"] for m in kp_matches])) if kp_matches else math.inf
    if math.isinf(base_mean) and math.isinf(kp_mean):
        err_delta = 0.0
    elif math.isinf(base_mean):
        err_delta = match_dist
    elif math.isinf(kp_mean):
        err_delta = -match_dist
    else:
        err_delta = base_mean - kp_mean
    tp_delta = len(kp_matches) - len(base_matches)
    improvement_score = tp_delta * 10.0 + err_delta
    improved = tp_delta > 0 or (tp_delta == 0 and err_delta > 0.10 and not lost_gt_ids)
    return {
        "sample_index": index,
        "sample_token": info["token"],
        "gt_count": len(gts),
        "baseline_pred_count": len(base_preds),
        "keypoint_pred_count": len(kp_preds),
        "baseline_tp": len(base_matches),
        "keypoint_tp": len(kp_matches),
        "tp_delta": tp_delta,
        "baseline_mean_center_error": None if math.isinf(base_mean) else base_mean,
        "keypoint_mean_center_error": None if math.isinf(kp_mean) else kp_mean,
        "center_error_delta": err_delta,
        "recovered_gt_ids": recovered_gt_ids,
        "lost_gt_ids": lost_gt_ids,
        "improvement_score": improvement_score,
        "improved": improved,
        "_gts": gts,
        "_baseline_preds": base_preds,
        "_keypoint_preds": kp_preds,
        "_baseline_matches": base_matches,
        "_keypoint_matches": kp_matches,
    }


def gt_polygon(box):
    x, y, _, dx, dy, _, yaw = box[:7]
    axis_x = np.array([math.cos(yaw), math.sin(yaw)])
    axis_y = np.array([-math.sin(yaw), math.cos(yaw)])
    center = np.array([x, y], dtype=np.float64)
    corners = [
        center + axis_x * dx / 2 + axis_y * dy / 2,
        center + axis_x * dx / 2 - axis_y * dy / 2,
        center - axis_x * dx / 2 - axis_y * dy / 2,
        center - axis_x * dx / 2 + axis_y * dy / 2,
    ]
    return np.asarray(corners)


def pred_polygon(pred, info):
    det = pred["det"]
    center = pred["center_lidar"][:2]
    width, length, _ = [float(v) for v in det["size"]]
    rot_global = quat_to_rotmat(det["rotation"])
    lidar2ego_r, _, ego2global_r, _ = transforms(info)
    global_to_lidar_r = (ego2global_r @ lidar2ego_r).T
    axis_x = global_to_lidar_r[:2, :3] @ rot_global[:, 0]
    axis_y = global_to_lidar_r[:2, :3] @ rot_global[:, 1]
    axis_x = axis_x / max(np.linalg.norm(axis_x), 1e-6)
    axis_y = axis_y / max(np.linalg.norm(axis_y), 1e-6)
    corners = [
        center + axis_x * length / 2 + axis_y * width / 2,
        center + axis_x * length / 2 - axis_y * width / 2,
        center - axis_x * length / 2 - axis_y * width / 2,
        center - axis_x * length / 2 + axis_y * width / 2,
    ]
    return np.asarray(corners)


def draw_panel(ax, title, info, gts, preds, matches, pred_color, bev_range: float):
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-bev_range, bev_range)
    ax.set_ylim(-bev_range, bev_range)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID_COLOR, linewidth=0.5)
    ax.axhline(0, color="#868e96", linewidth=0.8)
    ax.axvline(0, color="#868e96", linewidth=0.8)
    ax.scatter([0], [0], marker="^", color="#212529", s=50, label="ego")
    for gt in gts:
        poly = gt_polygon(gt["box"])
        ax.fill(poly[:, 0], poly[:, 1], facecolor=GT_COLOR, alpha=0.12, edgecolor=GT_COLOR, linewidth=1.2)
    matched_pred_ids = {m["pred"]["idx"] for m in matches}
    for pred in preds:
        poly = pred_polygon(pred, info)
        alpha = 0.28 if pred["idx"] in matched_pred_ids else 0.10
        linewidth = 1.8 if pred["idx"] in matched_pred_ids else 0.8
        ax.fill(poly[:, 0], poly[:, 1], facecolor=pred_color, alpha=alpha, edgecolor=pred_color, linewidth=linewidth)
        if pred["idx"] in matched_pred_ids:
            ax.text(
                pred["center_lidar"][0],
                pred["center_lidar"][1],
                f"{pred['name']} {pred['score']:.2f}",
                fontsize=6,
                color=pred_color,
            )
    ax.set_xlabel("lidar x (m)")
    ax.set_ylabel("lidar y (m)")


def render_bev_case(case_dir: Path, summary: dict, info, score_thr: float, match_dist: float, bev_range: float):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    base_mean = summary["baseline_mean_center_error"]
    kp_mean = summary["keypoint_mean_center_error"]
    draw_panel(
        axes[0],
        f"No keypoint | TP {summary['baseline_tp']} | mean err {base_mean if base_mean is not None else float('nan'):.3f}m",
        info,
        summary["_gts"],
        summary["_baseline_preds"],
        summary["_baseline_matches"],
        BASE_COLOR,
        bev_range,
    )
    draw_panel(
        axes[1],
        f"Keypoint | TP {summary['keypoint_tp']} | mean err {kp_mean if kp_mean is not None else float('nan'):.3f}m",
        info,
        summary["_gts"],
        summary["_keypoint_preds"],
        summary["_keypoint_matches"],
        KP_COLOR,
        bev_range,
    )
    fig.suptitle(
        (
            f"sample {summary['sample_index']} / {summary['sample_token']} | "
            f"score >= {score_thr:.2f}, match <= {match_dist:.1f}m | "
            f"TP delta {summary['tp_delta']}, error delta {summary['center_error_delta']:.3f}m"
        ),
        fontsize=11,
    )
    path = case_dir / "bev_baseline_vs_keypoint.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def canonical_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    for marker in ("samples/", "sweeps/"):
        if marker in normalized:
            return "/data/nuscene/" + marker + normalized.split(marker, 1)[1]
    return path


def render_camera_mosaic(case_dir: Path, info):
    images = []
    labels = []
    for cam_name in CAM_NAMES:
        cam = info["cams"].get(cam_name)
        if not cam:
            continue
        path = Path(canonical_path(cam["data_path"]))
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        image.thumbnail((420, 240))
        images.append(image.copy())
        labels.append(cam_name)
    if not images:
        return None
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    pad = 10
    label_h = 18
    cols = 3
    rows = int(math.ceil(len(images) / cols))
    canvas = Image.new("RGB", (cols * width + (cols + 1) * pad, rows * (height + label_h) + (rows + 1) * pad), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for idx, (image, label) in enumerate(zip(images, labels)):
        row = idx // cols
        col = idx % cols
        x = pad + col * (width + pad)
        y = pad + row * (height + label_h + pad)
        canvas.paste(image, (x, y + label_h))
        draw.text((x, y), label, fill=(20, 24, 28), font=font)
    path = case_dir / "camera_mosaic.jpg"
    canvas.save(path, quality=92)
    return path


def serializable_summary(summary: dict) -> dict:
    return {key: value for key, value in summary.items() if not key.startswith("_")}


def build_depth_model(cfg_path: str, checkpoint: str, device: torch.device):
    cfg = load_cfg(cfg_path)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, checkpoint, map_location="cpu")
    model.to(device)
    model.eval()
    return cfg, model


def run_depth_model(model, img_inputs_cpu, device: torch.device):
    img_inputs = to_device(img_inputs_cpu, device)
    with torch.no_grad():
        _, _, img_preds_list = model.extract_feat(points=None, img=img_inputs, img_metas=None)
        depth_logits = img_preds_list[0]["depths"][-1].detach().float().cpu()
    return depth_logits


def render_depth_cases(args, selected, out_dir: Path, device: torch.device):
    baseline_cfg, baseline_model = build_depth_model(args.baseline_config, args.baseline_checkpoint, device)
    kp_cfg = configure_kp_dataset(load_cfg(args.kp_config), args.ann_file, args.aux_cache_root, args.aux_score_thresh)
    dataset = build_dataset(kp_cfg.data.test)

    baseline_depths = {}
    baseline_confs = {}
    aux_heatmaps = {}
    img_inputs_by_index = {}
    for summary in selected:
        idx = summary["sample_index"]
        sample = dataset[idx]
        img_inputs = batch_img_inputs(unwrap_single_aug(sample["img_inputs"]))
        img_inputs_by_index[idx] = img_inputs
        baseline_logits = run_depth_model(baseline_model, img_inputs, device)
        baseline_depths[idx], baseline_confs[idx] = expected_depth(baseline_logits, baseline_cfg)
        aux_heatmaps[idx] = extract_aux_heatmap(img_inputs, len(CAM_NAMES), baseline_depths[idx].shape[-2:])
    del baseline_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    kp_model = build_model(kp_cfg.model, test_cfg=kp_cfg.get("test_cfg"))
    load_checkpoint(kp_model, args.kp_checkpoint, map_location="cpu")
    kp_model.to(device)
    kp_model.eval()
    for case_no, summary in enumerate(selected):
        idx = summary["sample_index"]
        case_dir = out_dir / f"case_{case_no:02d}_idx_{idx:04d}_{summary['sample_token'][:8]}"
        depth_dir = case_dir / "depth_compare"
        kp_logits = run_depth_model(kp_model, img_inputs_by_index[idx], device)
        kp_depth, kp_conf = expected_depth(kp_logits, kp_cfg)
        save_visualization(
            depth_dir,
            idx,
            baseline_depths[idx],
            kp_depth,
            baseline_confs[idx],
            kp_conf,
            aux_heatmaps[idx],
        )
        diff = kp_depth[: len(CAM_NAMES)] - baseline_depths[idx][: len(CAM_NAMES)]
        depth_summary = {
            "sample_index": idx,
            "sample_token": summary["sample_token"],
            "aux_token_count": count_aux_tokens(img_inputs_by_index[idx]),
            "mean_abs_depth_diff": float(np.mean(np.abs(diff))),
            "p95_abs_depth_diff": float(np.percentile(np.abs(diff), 95)),
            "max_abs_depth_diff": float(np.max(np.abs(diff))),
            "output_dir": str(depth_dir),
        }
        mmcv.dump(depth_summary, depth_dir / f"sample_{idx:04d}_summary.json")
    del kp_model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    enable_safe_inverse_fallback()
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    infos = load_infos(args.ann_file)
    baseline_results = load_results(repo_root / args.baseline_results)
    kp_results = load_results(repo_root / args.kp_results)

    summaries = []
    for index, info in enumerate(infos):
        token = info["token"]
        if token not in baseline_results or token not in kp_results:
            continue
        summary = summarize_sample(
            index,
            info,
            baseline_results[token],
            kp_results[token],
            args.score_thr,
            args.match_dist,
        )
        if summary["improved"]:
            summaries.append(summary)

    summaries.sort(key=lambda row: row["improvement_score"], reverse=True)
    selected = summaries[: args.top_k]
    if not selected:
        raise RuntimeError("No improved cases found with the current thresholds.")

    manifest = {
        "baseline_results": str(repo_root / args.baseline_results),
        "kp_results": str(repo_root / args.kp_results),
        "ann_file": args.ann_file,
        "score_threshold": args.score_thr,
        "match_distance": args.match_dist,
        "top_k": args.top_k,
        "num_improved_cases_found": len(summaries),
        "selected_cases": [],
    }

    for case_no, summary in enumerate(selected):
        idx = summary["sample_index"]
        case_dir = out_dir / f"case_{case_no:02d}_idx_{idx:04d}_{summary['sample_token'][:8]}"
        case_dir.mkdir(parents=True, exist_ok=True)
        info = infos[idx]
        bev_path = render_bev_case(case_dir, summary, info, args.score_thr, args.match_dist, args.bev_range)
        camera_path = render_camera_mosaic(case_dir, info)
        case_summary = serializable_summary(summary)
        case_summary["bev_visualization"] = str(bev_path)
        case_summary["camera_mosaic"] = None if camera_path is None else str(camera_path)
        case_summary["case_dir"] = str(case_dir)
        mmcv.dump(case_summary, case_dir / "case_summary.json")
        manifest["selected_cases"].append(case_summary)

    mmcv.dump([serializable_summary(row) for row in summaries], out_dir / "all_improved_cases_summary.json")
    mmcv.dump(manifest, out_dir / "manifest.json")

    if not args.skip_depth:
        device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
        render_depth_cases(args, selected, out_dir, device)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
