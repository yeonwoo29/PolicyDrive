import json
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import mmcv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS
from mmcv.runner import BaseModule


@PLUGIN_LAYERS.register_module()
class PerceptionDetectionAdapter(BaseModule):
    """Adapt perception outputs to the planning detector tensor format."""

    DEFAULT_CLASSES = (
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

    def __init__(
        self,
        result_paths: Union[str, Sequence[str]],
        info_paths: Optional[Union[str, Sequence[Optional[str]]]] = None,
        classes: Sequence[str] = DEFAULT_CLASSES,
        embed_dims: int = 256,
        max_num: Optional[int] = None,
        score_threshold: Optional[float] = 0.1,
        background_logit: float = -20.0,
        logit_eps: float = 1e-4,
        missing_policy: str = "fallback",
        fill_policy: str = "background",
        zero_init_feature: bool = True,
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        if missing_policy not in ("fallback", "error"):
            raise ValueError("missing_policy must be 'fallback' or 'error'")
        if fill_policy not in ("background", "keep_original"):
            raise ValueError("fill_policy must be 'background' or 'keep_original'")

        self.classes = tuple(classes)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.embed_dims = embed_dims
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.background_logit = background_logit
        self.logit_eps = logit_eps
        self.missing_policy = missing_policy
        self.fill_policy = fill_policy
        self.results = {}

        result_paths = self._as_list(result_paths)
        info_paths = self._align_info_paths(info_paths, len(result_paths))
        for result_path, info_path in zip(result_paths, info_paths):
            self._load_result_file(result_path, info_path)

        input_dims = 11 + len(self.classes) + 1
        self.feature_adapter = nn.Sequential(
            nn.Linear(input_dims, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        if zero_init_feature:
            nn.init.zeros_(self.feature_adapter[-1].weight)
            nn.init.zeros_(self.feature_adapter[-1].bias)

    @staticmethod
    def _as_list(value):
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    @staticmethod
    def _align_info_paths(info_paths, length):
        if info_paths is None:
            return [None] * length
        if isinstance(info_paths, (list, tuple)):
            info_paths = list(info_paths)
        else:
            info_paths = [info_paths]
        if len(info_paths) != length:
            raise ValueError("info_paths must have the same length as result_paths")
        return info_paths

    def _load_result_file(self, result_path: str, info_path: Optional[str] = None):
        result_path = os.path.expanduser(result_path)
        if result_path.endswith(".json"):
            self._load_nusc_json(result_path)
        elif result_path.endswith((".pkl", ".pickle")):
            self._load_mmdet_pkl(result_path, info_path)
        else:
            raise ValueError(f"Unsupported Perception result file: {result_path}")

    def _load_nusc_json(self, result_path: str):
        with open(result_path, "r") as f:
            payload = json.load(f)
        results = payload.get("results", payload)
        for token, annos in results.items():
            boxes, scores, labels = [], [], []
            for anno in annos:
                name = anno.get("detection_name")
                if name not in self.class_to_idx:
                    continue
                score = float(anno.get("detection_score", 0.0))
                if self.score_threshold is not None and score < self.score_threshold:
                    continue
                translation = anno["translation"]
                size = anno["size"]  # nuScenes stores [width, length, height].
                yaw = self._quat_to_yaw(anno["rotation"])
                velocity = anno.get("velocity", [0.0, 0.0])
                boxes.append(
                    [
                        translation[0],
                        translation[1],
                        translation[2],
                        size[1],
                        size[0],
                        size[2],
                        yaw,
                        velocity[0],
                        velocity[1],
                    ]
                )
                scores.append(score)
                labels.append(self.class_to_idx[name])
            self.results[token] = dict(
                boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 9),
                scores=np.asarray(scores, dtype=np.float32),
                labels=np.asarray(labels, dtype=np.int64),
                frame="global",
            )

    def _load_mmdet_pkl(self, result_path: str, info_path: Optional[str] = None):
        if info_path is None:
            raise ValueError("Perception pkl results require info_paths for token alignment")
        outputs = mmcv.load(result_path)
        infos = mmcv.load(info_path)["infos"]
        infos = sorted(infos, key=lambda x: x["timestamp"])
        if len(outputs) != len(infos):
            raise ValueError(
                f"Result/info length mismatch: {len(outputs)} vs {len(infos)}"
            )
        for output, info in zip(outputs, infos):
            det = output.get("pts_bbox", output)
            boxes_3d = det["boxes_3d"]
            boxes = boxes_3d.tensor.detach().cpu().numpy()
            scores = det["scores_3d"].detach().cpu().float().numpy()
            labels = det["labels_3d"].detach().cpu().long().numpy()
            if self.score_threshold is not None:
                keep = scores >= self.score_threshold
                boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            self.results[info["token"]] = dict(
                boxes=boxes.astype(np.float32).reshape(-1, 9),
                scores=scores.astype(np.float32),
                labels=labels.astype(np.int64),
                frame="lidar",
            )

    @staticmethod
    def _quat_to_yaw(quat: Sequence[float]) -> float:
        w, x, y, z = [float(v) for v in quat]
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    @staticmethod
    def _to_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    @staticmethod
    def _meta_get(meta: Dict, key: str):
        value = meta.get(key)
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return value

    def _get_img_metas(self, metas: Dict) -> Optional[List[Dict]]:
        img_metas = metas.get("img_metas") if metas is not None else None
        if img_metas is None:
            return None
        if hasattr(img_metas, "data"):
            img_metas = img_metas.data
        return img_metas

    def _global_to_lidar(self, boxes: np.ndarray, meta: Dict) -> np.ndarray:
        if len(boxes) == 0:
            return boxes
        t_global_inv = self._meta_get(meta, "T_global_inv")
        t_global = self._meta_get(meta, "T_global")
        if t_global_inv is None:
            raise KeyError("T_global_inv is required for nuScenes JSON detections")
        t_global_inv = np.asarray(t_global_inv, dtype=np.float32)
        centers_h = np.concatenate(
            [boxes[:, :3], np.ones((len(boxes), 1), dtype=np.float32)], axis=-1
        )
        local_centers = centers_h @ t_global_inv.T

        rot_inv = t_global_inv[:3, :3]
        velocity_global = np.concatenate(
            [boxes[:, 7:9], np.zeros((len(boxes), 1), dtype=np.float32)], axis=-1
        )
        local_velocity = velocity_global @ rot_inv.T

        if t_global is not None:
            t_global = np.asarray(t_global, dtype=np.float32)
            lidar_yaw_global = math.atan2(t_global[1, 0], t_global[0, 0])
        else:
            lidar_yaw_global = -math.atan2(t_global_inv[1, 0], t_global_inv[0, 0])
        local_yaw = boxes[:, 6] - lidar_yaw_global

        local = boxes.copy()
        local[:, :3] = local_centers[:, :3]
        local[:, 6] = local_yaw
        local[:, 7:9] = local_velocity[:, :2]
        return local

    def _encode_boxes(self, boxes: np.ndarray, device, dtype) -> torch.Tensor:
        encoded = np.zeros((len(boxes), 11), dtype=np.float32)
        if len(boxes) > 0:
            dims = np.clip(boxes[:, 3:6], 1e-3, None)
            encoded[:, :3] = boxes[:, :3]
            encoded[:, 3:6] = np.log(dims)
            encoded[:, 6] = np.sin(boxes[:, 6])
            encoded[:, 7] = np.cos(boxes[:, 6])
            encoded[:, 8:10] = boxes[:, 7:9]
        return torch.as_tensor(encoded, device=device, dtype=dtype)

    def _scores_to_logits(
        self, scores: np.ndarray, labels: np.ndarray, num_boxes: int, device, dtype
    ) -> torch.Tensor:
        logits = torch.full(
            (num_boxes, len(self.classes)),
            self.background_logit,
            device=device,
            dtype=dtype,
        )
        if num_boxes == 0:
            return logits
        clipped = np.clip(scores[:num_boxes], self.logit_eps, 1.0 - self.logit_eps)
        score_logits = np.log(clipped / (1.0 - clipped))
        row = torch.arange(num_boxes, device=device)
        col = torch.as_tensor(labels[:num_boxes], device=device, dtype=torch.long)
        logits[row, col] = torch.as_tensor(score_logits, device=device, dtype=dtype)
        return logits

    def _background_boxes(self, shape, device, dtype):
        boxes = torch.zeros(shape, device=device, dtype=dtype)
        boxes[..., 0] = 1000.0
        boxes[..., 1] = 1000.0
        boxes[..., 3:6] = 0.0
        boxes[..., 7] = 1.0
        return boxes

    def _make_feature(
        self, boxes: torch.Tensor, logits: torch.Tensor, scores: torch.Tensor
    ) -> torch.Tensor:
        class_prob = logits.sigmoid()
        feature_input = torch.cat([boxes, class_prob, scores.unsqueeze(-1)], dim=-1)
        return self.feature_adapter(feature_input)

    def forward(self, det_output: Dict, metas: Dict, anchor_encoder: nn.Module):
        if det_output is None:
            return det_output
        img_metas = self._get_img_metas(metas)
        if img_metas is None:
            if self.missing_policy == "fallback":
                return det_output
            raise KeyError("img_metas is required for PerceptionDetectionAdapter")

        orig_feature = det_output["instance_feature"]
        orig_anchor_embed = det_output["anchor_embed"]
        orig_logits = det_output["classification"][-1]
        orig_boxes = det_output["prediction"][-1]

        bs, num_anchor = orig_boxes.shape[:2]
        max_num = min(self.max_num or num_anchor, num_anchor)
        device, dtype = orig_boxes.device, orig_boxes.dtype

        if self.fill_policy == "keep_original":
            feature_out = orig_feature.detach().clone()
            logits_out = orig_logits.detach().clone()
            boxes_out = orig_boxes.detach().clone()
        else:
            feature_out = torch.zeros_like(orig_feature)
            logits_out = torch.full_like(orig_logits, self.background_logit)
            boxes_out = self._background_boxes(orig_boxes.shape, device, dtype)

        has_external = orig_boxes.new_zeros((bs,), dtype=torch.bool)

        for batch_idx, meta in enumerate(img_metas):
            token = meta.get("token")
            if token not in self.results:
                if self.missing_policy == "error":
                    raise KeyError(f"No Perception detection result for token {token}")
                if self.fill_policy == "background":
                    feature_out[batch_idx] = orig_feature[batch_idx].detach()
                    logits_out[batch_idx] = orig_logits[batch_idx].detach()
                    boxes_out[batch_idx] = orig_boxes[batch_idx].detach()
                continue

            entry = self.results[token]
            boxes = entry["boxes"]
            scores = entry["scores"]
            labels = entry["labels"]
            if entry["frame"] == "global":
                boxes = self._global_to_lidar(boxes, meta)
            order = np.argsort(-scores)[:max_num]
            boxes, scores, labels = boxes[order], scores[order], labels[order]
            num = len(boxes)
            if num == 0:
                has_external[batch_idx] = True
                continue

            encoded_boxes = self._encode_boxes(boxes, device, dtype)
            det_logits = self._scores_to_logits(scores, labels, num, device, dtype)
            det_scores = torch.as_tensor(scores, device=device, dtype=dtype)
            det_feature = self._make_feature(encoded_boxes, det_logits, det_scores)

            boxes_out[batch_idx, :num] = encoded_boxes
            logits_out[batch_idx, :num] = det_logits
            feature_out[batch_idx, :num] = det_feature
            has_external[batch_idx] = True

        with torch.no_grad():
            anchor_out = anchor_encoder(boxes_out.detach())
        missing_external = ~has_external
        if missing_external.any():
            anchor_out[missing_external] = orig_anchor_embed[missing_external].detach()

        adapted = dict(det_output)
        adapted["instance_feature"] = feature_out
        adapted["anchor_embed"] = anchor_out
        adapted["classification"] = [
            logits_out.detach().clone() for _ in det_output["classification"]
        ]
        adapted["prediction"] = [
            boxes_out.detach().clone() for _ in det_output["prediction"]
        ]
        adapted["quality"] = [None for _ in det_output.get("classification", [])]
        adapted["external_det_has_result"] = has_external
        return adapted
