from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

from ..builder import PIPELINES
from .loading import LoadAnnotationsBEVDepth, PrepareImageInputsPerception, get_mask


BASE_AUX_TOKEN_DIM = 54
TEMPORAL_AUX_TOKEN_DIM = 73
AUX_TOKEN_DIM = BASE_AUX_TOKEN_DIM + TEMPORAL_AUX_TOKEN_DIM
TEMPORAL_MAX_GAP_SEC = 1.5


def _resolve_aux_cache_path(aux_cache_root: str, image_filename: str) -> Path:
    normalized = image_filename.replace("\\", "/")
    anchor = "samples/"
    if anchor not in normalized:
        raise ValueError(f"Expected a nuScenes camera path containing '{anchor}', got: {image_filename}")
    relative = normalized.split(anchor, 1)[1]
    return Path(aux_cache_root) / "samples" / Path(relative).with_suffix(".npz")


@lru_cache(maxsize=512)
def _load_aux_npz(path_str: str) -> Optional[dict]:
    path = Path(path_str)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as payload:
        result = {}
        for key in payload.files:
            result[key] = payload[key]
    return result


def _apply_image_aug_to_points(
    points_xy: np.ndarray,
    resize: float,
    resize_dims: Tuple[int, int],
    crop: Tuple[int, int, int, int],
    flip: bool,
    rotate: float,
    out_size: Tuple[int, int],
) -> np.ndarray:
    transformed = points_xy.astype(np.float32, copy=True)
    out_h, out_w = out_size
    transformed *= resize
    transformed[:, 0] -= crop[0]
    transformed[:, 1] -= crop[1]
    if flip:
        transformed[:, 0] = out_w - transformed[:, 0]

    transformed[:, 0] -= out_w / 2.0
    transformed[:, 1] -= out_h / 2.0
    theta = rotate / 180.0 * np.pi
    rot = np.array(
        [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]],
        dtype=np.float32,
    )
    transformed[:, :2] = np.matmul(rot, transformed[:, :2].T).T
    transformed[:, 0] += out_w / 2.0
    transformed[:, 1] += out_h / 2.0
    return transformed


def _transform_boxes_xyxy(
    boxes_xyxy: np.ndarray,
    resize: float,
    resize_dims: Tuple[int, int],
    crop: Tuple[int, int, int, int],
    flip: bool,
    rotate: float,
    out_size: Tuple[int, int],
) -> np.ndarray:
    if boxes_xyxy.size == 0:
        return boxes_xyxy.astype(np.float32)
    corners = []
    for box in boxes_xyxy.astype(np.float32):
        x0, y0, x1, y1 = box.tolist()
        corners.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    corners = _apply_image_aug_to_points(corners, resize, resize_dims, crop, flip, rotate, out_size)
    corners = corners.reshape(-1, 4, 2)
    mins = corners.min(axis=1)
    maxs = corners.max(axis=1)
    return np.concatenate([mins, maxs], axis=1).astype(np.float32)


def _draw_disk(
    heatmap: torch.Tensor,
    x: int,
    y: int,
    value: float,
    radius: int = 1,
) -> None:
    h, w = heatmap.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yy = y + dy
            xx = x + dx
            if yy < 0 or yy >= h or xx < 0 or xx >= w:
                continue
            if dx == 0 and dy == 0:
                weight = 1.0
            else:
                weight = 0.5
            heatmap[yy, xx] = max(heatmap[yy, xx], float(value) * weight)


def _payload_array(payload: dict, key: str, shape: Tuple[int, ...], dtype=np.float32) -> np.ndarray:
    value = payload.get(key)
    if value is None:
        return np.zeros(shape, dtype=dtype)
    value = value.astype(dtype)
    if value.shape != shape:
        return np.zeros(shape, dtype=dtype)
    return value


def _box_center_size(box: np.ndarray) -> Tuple[float, float, float, float]:
    center_x = 0.5 * (float(box[0]) + float(box[2]))
    center_y = 0.5 * (float(box[1]) + float(box[3]))
    width = max(float(box[2]) - float(box[0]), 1.0)
    height = max(float(box[3]) - float(box[1]), 1.0)
    return center_x, center_y, width, height


@PIPELINES.register_module()
class PrepareImageInputsPerceptionAux(PrepareImageInputsPerception):
    def __init__(
        self,
        aux_cache_root: str,
        aux_max_detections: int = 20,
        aux_score_thresh: float = 0.1,
        aux_heatmap_downsample: int = 8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.aux_cache_root = aux_cache_root
        self.aux_max_detections = int(aux_max_detections)
        self.aux_score_thresh = float(aux_score_thresh)
        self.aux_heatmap_downsample = int(aux_heatmap_downsample)
        self.aux_token_dim = AUX_TOKEN_DIM

    def _build_aux_from_filename(
        self,
        filename: str,
        resize: float,
        resize_dims: Tuple[int, int],
        crop: Tuple[int, int, int, int],
        flip: bool,
        rotate: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_h, out_w = self.data_config["input_size"]
        heatmap_h = out_h // self.aux_heatmap_downsample
        heatmap_w = out_w // self.aux_heatmap_downsample
        heatmap = torch.zeros((1, heatmap_h, heatmap_w), dtype=torch.float32)
        tokens = torch.zeros((self.aux_max_detections, self.aux_token_dim), dtype=torch.float32)
        valid = torch.zeros((self.aux_max_detections,), dtype=torch.bool)

        cache_path = _resolve_aux_cache_path(self.aux_cache_root, filename)
        payload = _load_aux_npz(str(cache_path))
        if payload is None:
            return heatmap, tokens, valid

        boxes = payload.get("bboxes", np.zeros((0, 4), dtype=np.float32)).astype(np.float32)
        keypoints = payload.get("restored_keypoints", np.zeros((0, 12, 2), dtype=np.float32)).astype(np.float32)
        clip_raw = payload.get("clip_raw", np.zeros((0, 13), dtype=np.float32)).astype(np.float32)
        scores = payload.get("scores", np.zeros((0,), dtype=np.float32)).astype(np.float32)
        gates = payload.get("restoration_gate", np.zeros((0, 12), dtype=np.float32)).astype(np.float32)
        has_temporal_payload = "temporal_valid" in payload
        count = int(scores.shape[0])
        prev_boxes = _payload_array(payload, "prev_bboxes", (count, 4))
        prev_keypoints = _payload_array(payload, "prev_keypoints", (count, 12, 2))
        prev_scores = _payload_array(payload, "prev_scores", (count,))
        temporal_valid = _payload_array(payload, "temporal_valid", (count,))
        temporal_quality = _payload_array(payload, "temporal_quality", (count,))
        match_ious = _payload_array(payload, "match_ious", (count,))
        center_ratios = _payload_array(payload, "center_ratios", (count,))
        time_deltas = _payload_array(payload, "time_deltas", (count,))

        if boxes.size == 0 or keypoints.size == 0 or clip_raw.size == 0 or scores.size == 0:
            return heatmap, tokens, valid

        boxes = _transform_boxes_xyxy(boxes, resize, resize_dims, crop, flip, rotate, (out_h, out_w))
        prev_boxes = _transform_boxes_xyxy(prev_boxes, resize, resize_dims, crop, flip, rotate, (out_h, out_w))
        keypoints = keypoints.reshape(-1, 2)
        keypoints = _apply_image_aug_to_points(keypoints, resize, resize_dims, crop, flip, rotate, (out_h, out_w))
        keypoints = keypoints.reshape(-1, 12, 2)
        prev_keypoints = prev_keypoints.reshape(-1, 2)
        prev_keypoints = _apply_image_aug_to_points(prev_keypoints, resize, resize_dims, crop, flip, rotate, (out_h, out_w))
        prev_keypoints = prev_keypoints.reshape(-1, 12, 2)

        order = np.argsort(-scores)
        keep_count = 0
        for det_idx in order:
            if keep_count >= self.aux_max_detections:
                break
            score = float(scores[det_idx])
            if score < self.aux_score_thresh:
                continue

            box = boxes[det_idx]
            kps = keypoints[det_idx]
            gate = gates[det_idx] if len(gates) > det_idx else np.zeros((12,), dtype=np.float32)

            center_x, center_y, width, height = _box_center_size(box)
            overlaps_view = box[2] > 0 and box[0] < out_w and box[3] > 0 and box[1] < out_h
            if not overlaps_view:
                continue

            prev_box = prev_boxes[det_idx] if len(prev_boxes) > det_idx else np.zeros((4,), dtype=np.float32)
            prev_kps = prev_keypoints[det_idx] if len(prev_keypoints) > det_idx else np.zeros((12, 2), dtype=np.float32)
            prev_score = float(prev_scores[det_idx]) if len(prev_scores) > det_idx else 0.0
            temporal_is_valid = float(temporal_valid[det_idx]) if len(temporal_valid) > det_idx else 0.0
            temporal_is_valid = 1.0 if temporal_is_valid > 0.5 else 0.0
            match_iou = float(match_ious[det_idx]) if len(match_ious) > det_idx else 0.0
            center_ratio = float(center_ratios[det_idx]) if len(center_ratios) > det_idx else 0.0
            dt_sec = float(time_deltas[det_idx]) if len(time_deltas) > det_idx else 0.0
            dt_sec = max(dt_sec, 1e-3) if temporal_is_valid > 0.0 else 1.0
            quality = float(temporal_quality[det_idx]) if len(temporal_quality) > det_idx else 0.0
            quality = float(np.clip(quality, 0.0, 1.0)) * temporal_is_valid

            prev_center_x, prev_center_y, prev_width, prev_height = _box_center_size(prev_box)
            delta_center = np.asarray(
                [(center_x - prev_center_x) / out_w, (center_y - prev_center_y) / out_h],
                dtype=np.float32,
            )
            center_velocity = np.clip(delta_center / dt_sec, -4.0, 4.0).astype(np.float32)
            delta_size = np.asarray(
                [
                    np.log(max(width, 1.0) / max(prev_width, 1.0)),
                    np.log(max(height, 1.0) / max(prev_height, 1.0)),
                ],
                dtype=np.float32,
            )
            size_velocity = np.clip(delta_size / dt_sec, -4.0, 4.0).astype(np.float32)
            prev_box_feature = np.asarray(
                [prev_center_x / out_w, prev_center_y / out_h, prev_width / out_w, prev_height / out_h],
                dtype=np.float32,
            )
            delta_box_feature = np.asarray(
                [
                    delta_center[0],
                    delta_center[1],
                    (width - prev_width) / out_w,
                    (height - prev_height) / out_h,
                ],
                dtype=np.float32,
            )
            prev_kps_feature = np.stack([prev_kps[:, 0] / out_w, prev_kps[:, 1] / out_h], axis=1).reshape(-1)
            delta_kps_feature = np.stack(
                [(kps[:, 0] - prev_kps[:, 0]) / out_w, (kps[:, 1] - prev_kps[:, 1]) / out_h],
                axis=1,
            ).reshape(-1)
            kp_delta_dist = np.linalg.norm(delta_kps_feature.reshape(12, 2), axis=1)
            mean_kp_delta = float(kp_delta_dist.mean())
            max_kp_delta = float(kp_delta_dist.max())
            mean_kp_velocity = float(np.clip(mean_kp_delta / dt_sec, 0.0, 4.0))
            center_ratio_feature = float(np.clip(center_ratio, 0.0, 2.0) / 2.0)
            dt_norm = float(np.clip(dt_sec, 0.0, TEMPORAL_MAX_GAP_SEC) / TEMPORAL_MAX_GAP_SEC)

            if temporal_is_valid <= 0.0:
                prev_box_feature *= 0.0
                delta_box_feature *= 0.0
                prev_kps_feature *= 0.0
                delta_kps_feature *= 0.0
                delta_center *= 0.0
                center_velocity *= 0.0
                delta_size *= 0.0
                size_velocity *= 0.0
                mean_kp_delta = 0.0
                max_kp_delta = 0.0
                mean_kp_velocity = 0.0
                prev_score = 0.0
                match_iou = 0.0
                center_ratio_feature = 0.0
                dt_norm = 0.0

            temporal_scalars = np.asarray(
                [
                    temporal_is_valid,
                    quality,
                    prev_score,
                    match_iou,
                    center_ratio_feature,
                    dt_norm,
                    delta_center[0],
                    delta_center[1],
                    center_velocity[0],
                    center_velocity[1],
                    delta_size[0],
                    delta_size[1],
                    size_velocity[0],
                    size_velocity[1],
                    mean_kp_delta,
                    mean_kp_velocity,
                    max_kp_delta,
                ],
                dtype=np.float32,
            )
            temporal_features = np.concatenate(
                [
                    temporal_scalars,
                    prev_box_feature,
                    delta_box_feature,
                    prev_kps_feature.astype(np.float32),
                    delta_kps_feature.astype(np.float32),
                ],
                axis=0,
            )
            if temporal_features.shape[0] != TEMPORAL_AUX_TOKEN_DIM:
                raise RuntimeError(f"Unexpected temporal token dim: {temporal_features.shape[0]}")

            token = np.concatenate(
                [
                    np.asarray(
                        [center_x / out_w, center_y / out_h, width / out_w, height / out_h],
                        dtype=np.float32,
                    ),
                    np.stack([kps[:, 0] / out_w, kps[:, 1] / out_h], axis=1).reshape(-1).astype(np.float32),
                    clip_raw[det_idx].astype(np.float32),
                    gate.astype(np.float32),
                    np.asarray([score], dtype=np.float32),
                    temporal_features,
                ],
                axis=0,
            )

            tokens[keep_count] = torch.from_numpy(token)
            valid[keep_count] = True

            heatmap_score = score
            if has_temporal_payload:
                heatmap_score = score * (0.4 + 0.6 * quality)
            for point in kps:
                x = int(round(float(point[0]) / self.aux_heatmap_downsample))
                y = int(round(float(point[1]) / self.aux_heatmap_downsample))
                _draw_disk(heatmap[0], x, y, heatmap_score, radius=1)
            center_px_x = int(round(center_x / self.aux_heatmap_downsample))
            center_px_y = int(round(center_y / self.aux_heatmap_downsample))
            _draw_disk(heatmap[0], center_px_x, center_px_y, heatmap_score, radius=1)
            keep_count += 1

        return heatmap, tokens, valid

    def get_inputs(self, results, flip=None, scale=None):
        imgs = []
        masks = []
        gt_depth = []
        sensor2egos = []
        ego2globals = []
        intrins = []
        post_rots = []
        post_trans = []
        aux_heatmaps = []
        aux_tokens = []
        aux_valid_masks = []
        cam_names = self.choose_cams()
        results["cam_names"] = cam_names
        canvas = []

        for cam_name in cam_names:
            cam_data = results["curr"]["cams"][cam_name]
            filename = cam_data["data_path"]
            img = Image.open(filename)
            mask_filename = filename.replace("samples/", "samples_instance_mask/")[:-4] + ".pt"
            mask = get_mask(mask_filename)
            post_rot = torch.eye(2)
            post_tran = torch.zeros(2)
            intrin = torch.Tensor(cam_data["cam_intrinsic"])

            sensor2ego, ego2global = self.get_sensor_transforms(results["curr"], cam_name)
            img_augs = self.sample_augmentation(H=img.height, W=img.width, flip=flip, scale=scale)
            resize, resize_dims, crop, flip, rotate, depth_scale = img_augs
            img, mask, post_rot2, post_tran2 = self.img_mask_transform(
                img,
                mask,
                post_rot,
                post_tran,
                resize,
                resize_dims,
                crop,
                flip,
                rotate,
            )
            mask = torch.Tensor((np.array(mask) > 0.25))

            aux_heatmap, aux_token, aux_valid = self._build_aux_from_filename(
                filename,
                resize,
                resize_dims,
                crop,
                flip,
                rotate,
            )

            if self.load_point_label:
                point_filename = filename.replace("samples/", "samples_point_label/").replace(".jpg", ".npy")
                if Path(point_filename).exists():
                    point_label = np.load(point_filename).astype(np.float64)[:4].T
                    point_depth_augmented, _ = self.point_label_transform(
                        point_label,
                        resize,
                        self.data_config["input_size"],
                        crop,
                        flip,
                        rotate,
                    )
                    point_depth_augmented = point_depth_augmented / depth_scale
                else:
                    point_depth_augmented = torch.zeros(self.data_config["input_size"])
                gt_depth.append(point_depth_augmented)

            post_tran = torch.zeros(3)
            post_rot = torch.eye(3)
            post_tran[:2] = post_tran2
            post_rot[:2, :2] = post_rot2
            post_rot[2, 2] = 1 / depth_scale

            canvas.append(np.array(img))
            imgs.append(self.normalize_img(img))
            masks.append(mask)
            aux_heatmaps.append(aux_heatmap)
            aux_tokens.append(aux_token)
            aux_valid_masks.append(aux_valid)

            if self.sequential:
                assert "adjacent" in results
                for adj_info in results["adjacent"]:
                    filename_adj = adj_info["cams"][cam_name]["data_path"]
                    img_adjacent = Image.open(filename_adj)
                    img_adjacent = self.img_transform_core(
                        img_adjacent,
                        resize_dims=resize_dims,
                        crop=crop,
                        flip=flip,
                        rotate=rotate,
                    )
                    imgs.append(self.normalize_img(img_adjacent))
                    aux_heatmap_adj, aux_token_adj, aux_valid_adj = self._build_aux_from_filename(
                        filename_adj,
                        resize,
                        resize_dims,
                        crop,
                        flip,
                        rotate,
                    )
                    aux_heatmaps.append(aux_heatmap_adj)
                    aux_tokens.append(aux_token_adj)
                    aux_valid_masks.append(aux_valid_adj)

            intrins.append(intrin)
            sensor2egos.append(sensor2ego)
            ego2globals.append(ego2global)
            post_rots.append(post_rot)
            post_trans.append(post_tran)

        if self.sequential:
            for adj_info in results["adjacent"]:
                post_trans.extend(post_trans[: len(cam_names)])
                post_rots.extend(post_rots[: len(cam_names)])
                intrins.extend(intrins[: len(cam_names)])
                for cam_name in cam_names:
                    sensor2ego, ego2global = self.get_sensor_transforms(adj_info, cam_name)
                    sensor2egos.append(sensor2ego)
                    ego2globals.append(ego2global)

        imgs = torch.stack(imgs)
        masks = torch.stack(masks)
        sensor2egos = torch.stack(sensor2egos)
        ego2globals = torch.stack(ego2globals)
        intrins = torch.stack(intrins)
        post_rots = torch.stack(post_rots)
        post_trans = torch.stack(post_trans)
        aux_heatmaps = torch.stack(aux_heatmaps)
        aux_tokens = torch.stack(aux_tokens)
        aux_valid_masks = torch.stack(aux_valid_masks)

        results["canvas"] = canvas
        results["gt_fg"] = masks
        if self.load_point_label:
            results["gt_depth"] = torch.stack(gt_depth)
        return (
            imgs,
            sensor2egos,
            ego2globals,
            intrins,
            post_rots,
            post_trans,
            aux_heatmaps,
            aux_tokens,
            aux_valid_masks,
        )


@PIPELINES.register_module()
class LoadAnnotationsBEVDepthAux(LoadAnnotationsBEVDepth):
    def __call__(self, results):
        base_inputs = results["img_inputs"][:6]
        extras = results["img_inputs"][6:]
        results["img_inputs"] = base_inputs
        results = super().__call__(results)
        imgs, rots, trans, intrins = results["img_inputs"][:4]
        post_rots, post_trans = results["img_inputs"][4:6]
        bda_rot = results["img_inputs"][6]
        aux_heatmaps, aux_tokens, aux_valid_masks = extras
        results["img_inputs"] = (
            imgs,
            rots,
            trans,
            intrins,
            post_rots,
            post_trans,
            bda_rot,
            aux_heatmaps,
            aux_tokens,
            aux_valid_masks,
        )
        return results
