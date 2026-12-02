import argparse
import json
import math
import os
import gc

import cv2
import matplotlib
matplotlib.use("Agg")
import mmcv
import numpy as np
import torch
from mmcv import Config
from mmdet.datasets import build_dataset

import sys
sys.path.append(".")

from projects.mmdet3d_plugin.datasets.nuscenes_3d_dataset import get_T_global
from tools.visualization.bev_render import BEVRender


ALIASES = {
    "person": "pedestrian",
}


def quat_to_yaw(quat):
    w, x, y, z = [float(v) for v in quat]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def load_perception_json(path, wanted_names, class_to_idx, score_thr, wanted_tokens=None):
    wanted_names = {ALIASES.get(name, name) for name in wanted_names}
    wanted_tokens = None if wanted_tokens is None else set(wanted_tokens)
    with open(path, "r") as f:
        payload = json.load(f)
    raw_results = payload.get("results", payload)

    results = {}
    for token, annos in raw_results.items():
        if wanted_tokens is not None and token not in wanted_tokens:
            continue
        boxes, scores, labels = [], [], []
        for anno in annos:
            name = ALIASES.get(anno.get("detection_name"), anno.get("detection_name"))
            if name not in wanted_names or name not in class_to_idx:
                continue
            score = float(anno.get("detection_score", 0.0))
            if score < score_thr:
                continue
            translation = anno["translation"]
            size = anno["size"]  # nuScenes: width, length, height
            velocity = anno.get("velocity", [0.0, 0.0])
            boxes.append(
                [
                    translation[0],
                    translation[1],
                    translation[2],
                    size[1],
                    size[0],
                    size[2],
                    quat_to_yaw(anno["rotation"]),
                    velocity[0],
                    velocity[1],
                ]
            )
            scores.append(score)
            labels.append(class_to_idx[name])
        results[token] = (
            np.asarray(boxes, dtype=np.float32).reshape(-1, 9),
            np.asarray(scores, dtype=np.float32),
            np.asarray(labels, dtype=np.int64),
        )
    return results


def global_to_lidar(boxes, info):
    if len(boxes) == 0:
        return boxes
    t_global = get_T_global(info).astype(np.float32)
    t_global_inv = np.linalg.inv(t_global).astype(np.float32)

    centers_h = np.concatenate(
        [boxes[:, :3], np.ones((len(boxes), 1), dtype=np.float32)], axis=-1
    )
    local_centers = centers_h @ t_global_inv.T

    rot_inv = t_global_inv[:3, :3]
    velocity_global = np.concatenate(
        [boxes[:, 7:9], np.zeros((len(boxes), 1), dtype=np.float32)], axis=-1
    )
    local_velocity = velocity_global @ rot_inv.T
    lidar_yaw_global = math.atan2(t_global[1, 0], t_global[0, 0])

    local = boxes.copy()
    local[:, :3] = local_centers[:, :3]
    local[:, 6] = boxes[:, 6] - lidar_yaw_global
    local[:, 7:9] = local_velocity[:, :2]
    return local


def as_tensor(value, dtype=None):
    if isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(value, dtype=dtype)


def make_merged_detection(result, perception_entry, info, replace_label_ids):
    boxes = as_tensor(result["boxes_3d"]).detach().cpu()
    scores = as_tensor(result["scores_3d"]).detach().cpu()
    labels = as_tensor(result["labels_3d"]).detach().cpu().long()
    instance_ids = as_tensor(result.get("instance_ids", torch.arange(len(labels)))).detach().cpu().long()

    keep_old = torch.ones_like(labels, dtype=torch.bool)
    for label_id in replace_label_ids:
        keep_old &= labels != int(label_id)

    old_boxes = boxes[keep_old]
    old_scores = scores[keep_old]
    old_labels = labels[keep_old]
    old_instance_ids = instance_ids[keep_old]

    geo_boxes_np, geo_scores_np, geo_labels_np = perception_entry
    geo_boxes_np = global_to_lidar(geo_boxes_np, info)

    if len(geo_boxes_np) > 0:
        geo_boxes = torch.zeros((len(geo_boxes_np), boxes.shape[1]), dtype=boxes.dtype)
        geo_boxes[:, : min(geo_boxes_np.shape[1], boxes.shape[1])] = torch.as_tensor(
            geo_boxes_np[:, : min(geo_boxes_np.shape[1], boxes.shape[1])],
            dtype=boxes.dtype,
        )
        geo_scores = torch.as_tensor(geo_scores_np, dtype=scores.dtype)
        geo_labels = torch.as_tensor(geo_labels_np, dtype=labels.dtype)
        geo_instance_ids = torch.arange(
            100000, 100000 + len(geo_labels), dtype=old_instance_ids.dtype
        )
        boxes_out = torch.cat([old_boxes, geo_boxes], dim=0)
        scores_out = torch.cat([old_scores, geo_scores], dim=0)
        labels_out = torch.cat([old_labels, geo_labels], dim=0)
        ids_out = torch.cat([old_instance_ids, geo_instance_ids], dim=0)
    else:
        boxes_out, scores_out, labels_out, ids_out = (
            old_boxes,
            old_scores,
            old_labels,
            old_instance_ids,
        )

    merged = {
        "boxes_3d": boxes_out,
        "scores_3d": scores_out,
        "labels_3d": labels_out,
        "instance_ids": ids_out,
    }
    return merged


def render_bev_pred(bev_render, data, original_result, merged_det, out_path, keep_motion):
    bev_render.reset_canvas()
    bev_render.draw_detection_pred(merged_det)
    if keep_motion:
        bev_render.draw_track_pred(original_result)
        bev_render.draw_motion_pred(original_result)
    bev_render.draw_map_pred(original_result)
    bev_render.draw_planning_pred(data, original_result)
    bev_render._render_sdc_car()
    bev_render.save_fig(out_path)
    bev_render.close()


def build_video(image_dir, output_path, fps, downsample):
    imgs = sorted(
        os.path.join(image_dir, name)
        for name in os.listdir(image_dir)
        if name.lower().endswith((".jpg", ".png"))
    )
    writer = None
    for img_path in imgs:
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        if downsample > 1:
            img = cv2.resize(
                img,
                (max(1, w // downsample), max(1, h // downsample)),
                interpolation=cv2.INTER_AREA,
            )
        if writer is None:
            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                img.shape[:2][::-1],
            )
        writer.write(img)
    if writer is not None:
        writer.release()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render BEV predictions with car/person boxes replaced by Perception detections."
    )
    parser.add_argument("config")
    parser.add_argument("--result-path", required=True)
    parser.add_argument("--perception-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--classes", nargs="+", default=["car", "pedestrian"])
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=81)
    parser.add_argument("--interval", type=int, default=1)
    parser.add_argument("--bev-dpi", type=int, default=180)
    parser.add_argument("--keep-motion", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--downsample", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    dataset = build_dataset(cfg.data.val)
    results = mmcv.load(args.result_path)

    class_to_idx = {name: i for i, name in enumerate(dataset.CLASSES)}
    wanted_names = [ALIASES.get(name, name) for name in args.classes]
    replace_label_ids = [class_to_idx[name] for name in wanted_names if name in class_to_idx]
    perception_results = load_perception_json(
        args.perception_json, wanted_names, class_to_idx, args.score_thr
    )

    bev_pred_dir = os.path.join(args.out_dir, "bev_pred")
    os.makedirs(bev_pred_dir, exist_ok=True)
    bev_render = BEVRender(
        dict(
            draw_pred=True,
            det=True,
            track=args.keep_motion,
            motion=args.keep_motion,
            map=True,
            planning=True,
            diffusing_gt=False,
        ),
        args.out_dir,
        dpi=args.bev_dpi,
    )

    end = min(args.end, len(results), len(dataset.data_infos))
    rendered = 0
    missing = 0
    for idx in mmcv.track_iter_progress(range(args.start, end, args.interval)):
        info = dataset.data_infos[idx]
        token = info["token"]
        if token not in perception_results:
            missing += 1
            perception_entry = (
                np.zeros((0, 9), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        else:
            perception_entry = perception_results[token]
        data = dataset.get_data_info(idx)
        original = results[idx]["img_bbox"]
        merged_det = make_merged_detection(
            original, perception_entry, info, replace_label_ids
        )
        out_path = os.path.join(bev_pred_dir, f"{idx:04d}.png")
        render_bev_pred(bev_render, data, original, merged_det, out_path, args.keep_motion)
        rendered += 1
        gc.collect()

    if args.video:
        build_video(
            bev_pred_dir,
            os.path.join(args.out_dir, "bev_pred_perception_car_person.mp4"),
            args.fps,
            args.downsample,
        )

    print(f"rendered={rendered}")
    print(f"missing_perception_tokens={missing}")
    print(f"bev_pred_dir={bev_pred_dir}")
    print(f"perception_json={args.perception_json}")


if __name__ == "__main__":
    main()
