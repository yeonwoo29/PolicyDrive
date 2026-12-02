import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from mmdet.datasets import build_dataset

import sys

sys.path.append(".")

from tools.make_official_top10_videos import load_config, load_results
from tools.visualization.visualize_perception_car_person_bev import (
    global_to_lidar,
    load_perception_json,
)


DEFAULT_CONFIG = (
    "projects/configs/planning_configs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_"
    "shape_pen10_seed0_h128_y005_res01_evalfix2.py"
)
DEFAULT_PLANNING_RESULTS = (
    "work_dirs/0709_vis/results.pkl"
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


def unwrap_result(result):
    return result["img_bbox"] if isinstance(result, dict) and "img_bbox" in result else result


def take_topk(boxes, scores, labels, topk):
    if topk <= 0 or len(scores) <= topk:
        return boxes, scores, labels
    order = np.argsort(scores)[::-1][:topk]
    return boxes[order], scores[order], labels[order]


def prediction_arrays(result, target_ids, score_thr, topk):
    boxes = as_numpy(result["boxes_3d"]).astype(np.float32)
    scores = as_numpy(result["scores_3d"]).astype(np.float32)
    labels = as_numpy(result["labels_3d"]).astype(np.int64)
    keep = np.isin(labels, list(target_ids)) & (scores >= score_thr)
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    return take_topk(boxes, scores, labels, topk)


def perception_arrays(perception_entry, info, score_thr, topk):
    boxes, scores, labels = perception_entry
    boxes = global_to_lidar(boxes, info).astype(np.float32)
    scores = scores.astype(np.float32)
    labels = labels.astype(np.int64)
    keep = scores >= score_thr
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    return take_topk(boxes, scores, labels, topk)


def mean_gt_center_distance(gt_boxes, gt_labels, pred_boxes, pred_labels, target_ids, penalty):
    gt_keep = np.isin(gt_labels, list(target_ids))
    gt_boxes = gt_boxes[gt_keep]
    gt_labels = gt_labels[gt_keep]
    if len(gt_labels) == 0:
        return None

    distances = []
    for gt_box, gt_label in zip(gt_boxes, gt_labels):
        pred_keep = pred_labels == int(gt_label)
        if not pred_keep.any():
            distances.append(float(penalty))
            continue
        pred_xy = pred_boxes[pred_keep, :2]
        dist = np.linalg.norm(pred_xy - gt_box[None, :2], axis=-1)
        distances.append(float(dist.min()))
    return float(np.mean(distances))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--planning-results", default=DEFAULT_PLANNING_RESULTS)
    parser.add_argument("--perception-json", default=DEFAULT_PERCEPTION_JSON)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=0, help="0 or negative means all ranked rows.")
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--topk-boxes", type=int, default=10)
    parser.add_argument("--penalty", type=float, default=20.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    dataset = build_dataset(cfg.data.test.eval_config)
    planning_results = load_results(args.planning_results)

    class_to_idx = {name: i for i, name in enumerate(dataset.CLASSES)}
    target_ids = {class_to_idx["car"], class_to_idx["pedestrian"]}
    perception_results = load_perception_json(
        args.perception_json, ["car", "pedestrian"], class_to_idx, args.score_thr
    )

    rows = []
    n = min(len(dataset), len(planning_results))
    for idx in range(n):
        data = dataset.get_data_info(idx)
        info = dataset.data_infos[idx]
        gt_boxes = as_numpy(data["gt_bboxes_3d"]).astype(np.float32)
        gt_labels = as_numpy(data["gt_labels_3d"]).astype(np.int64)
        gt_keep = np.isin(gt_labels, list(target_ids))
        gt_count = int(gt_keep.sum())
        if gt_count == 0:
            continue

        result = unwrap_result(planning_results[idx])
        dd_boxes, dd_scores, dd_labels = prediction_arrays(
            result, target_ids, args.score_thr, args.topk_boxes
        )
        geo_entry = perception_results.get(
            info["token"],
            (
                np.zeros((0, 9), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            ),
        )
        geo_boxes, geo_scores, geo_labels = perception_arrays(
            geo_entry, info, args.score_thr, args.topk_boxes
        )

        dd_dist = mean_gt_center_distance(
            gt_boxes, gt_labels, dd_boxes, dd_labels, target_ids, args.penalty
        )
        geo_dist = mean_gt_center_distance(
            gt_boxes, gt_labels, geo_boxes, geo_labels, target_ids, args.penalty
        )
        if dd_dist is None or geo_dist is None:
            continue
        improvement = dd_dist - geo_dist
        rows.append(
            {
                "idx": idx,
                "token": info["token"],
                "perception_better_m": improvement,
                "planning_mean_gt_center_dist_m": dd_dist,
                "perception_mean_gt_center_dist_m": geo_dist,
                "gt_car_ped_count": gt_count,
                "planning_car_ped_count": int(len(dd_labels)),
                "perception_car_ped_count": int(len(geo_labels)),
            }
        )

    rows.sort(key=lambda row: row["perception_better_m"], reverse=True)
    selected = rows if args.limit <= 0 else rows[: args.limit]
    for rank, row in enumerate(selected, 1):
        row["rank"] = rank

    tag = "all" if args.limit <= 0 else f"top{args.limit}"
    csv_path = out_dir / f"perception_better_rank_{tag}.csv"
    index_path = out_dir / f"perception_better_{tag}_indices.txt"
    fieldnames = [
        "rank",
        "idx",
        "token",
        "perception_better_m",
        "planning_mean_gt_center_dist_m",
        "perception_mean_gt_center_dist_m",
        "gt_car_ped_count",
        "planning_car_ped_count",
        "perception_car_ped_count",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in selected:
            writer.writerow(row)
    index_path.write_text("\n".join(str(row["idx"]) for row in selected) + "\n")

    print(f"wrote {csv_path}")
    print(f"wrote {index_path}")
    print("top rows:")
    for row in selected[:20]:
        print(
            "rank={rank:04d} idx={idx} improve={perception_better_m:.3f} "
            "dd={planning_mean_gt_center_dist_m:.3f} "
            "geo={perception_mean_gt_center_dist_m:.3f} gt={gt_car_ped_count}".format(
                **row
            )
        )


if __name__ == "__main__":
    main()
