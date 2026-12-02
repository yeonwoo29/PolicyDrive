from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from handoff_common import (
    KEYPOINT_NAMES,
    ctdet_detections_to_array,
    detections_to_array,
    make_ctdet_detector,
    make_multi_pose_detector,
    resolve_path,
)


BBOX_DETECTION_DIM = 5
KEYPOINT_OFFSET = 5
KEYPOINT_DETECTION_DIM = 5 + len(KEYPOINT_NAMES) * 2


def _ensure_image(image_or_path: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image_or_path, np.ndarray):
        image = image_or_path
    else:
        image = cv2.imread(str(resolve_path(image_or_path)))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_or_path}")
    return image


def _sort_bbox_detections(
    detections: np.ndarray,
    score_thresh: float,
    max_detections: int,
) -> np.ndarray:
    if len(detections) == 0:
        return np.zeros((0, BBOX_DETECTION_DIM), dtype=np.float32)
    kept = detections[detections[:, 4] >= score_thresh]
    if len(kept) == 0:
        return np.zeros((0, BBOX_DETECTION_DIM), dtype=np.float32)
    order = np.argsort(-kept[:, 4])
    if max_detections > 0:
        order = order[:max_detections]
    return kept[order]


def _sort_keypoint_detections(detections: np.ndarray, score_thresh: float) -> np.ndarray:
    if len(detections) == 0:
        return np.zeros((0, KEYPOINT_DETECTION_DIM), dtype=np.float32)
    kept = detections[detections[:, 4] >= score_thresh]
    if len(kept) == 0:
        return np.zeros((0, KEYPOINT_DETECTION_DIM), dtype=np.float32)
    order = np.argsort(-kept[:, 4])
    return kept[order]


def _run_detector_with_safe_k(detector, image: np.ndarray) -> dict:
    original_k = int(detector.opt.K)
    images, meta = detector.pre_process(image, scale=1.0)
    safe_k = int(min(original_k, int(meta["out_height"]) * int(meta["out_width"])))
    detector.opt.K = max(1, safe_k)
    try:
        return detector.run(image)
    finally:
        detector.opt.K = original_k


def _clip_bbox_xyxy(bbox_xyxy: np.ndarray, width: int, height: int) -> np.ndarray:
    clipped = np.asarray(bbox_xyxy, dtype=np.float32).copy()
    clipped[[0, 2]] = np.clip(clipped[[0, 2]], 0, max(width - 1, 0))
    clipped[[1, 3]] = np.clip(clipped[[1, 3]], 0, max(height - 1, 0))
    if clipped[2] <= clipped[0]:
        clipped[2] = min(float(width), clipped[0] + 1.0)
    if clipped[3] <= clipped[1]:
        clipped[3] = min(float(height), clipped[1] + 1.0)
    return clipped


def _expand_bbox_xyxy(
    bbox_xyxy: np.ndarray,
    margin_ratio: float,
) -> np.ndarray:
    expanded = np.asarray(bbox_xyxy, dtype=np.float32).copy()
    box_w = max(float(expanded[2] - expanded[0]), 1.0)
    box_h = max(float(expanded[3] - expanded[1]), 1.0)
    expanded[0] -= box_w * margin_ratio
    expanded[1] -= box_h * margin_ratio
    expanded[2] += box_w * margin_ratio
    expanded[3] += box_h * margin_ratio
    expanded[0] = np.floor(expanded[0])
    expanded[1] = np.floor(expanded[1])
    expanded[2] = np.ceil(expanded[2])
    expanded[3] = np.ceil(expanded[3])
    if expanded[2] <= expanded[0]:
        expanded[2] = expanded[0] + 1.0
    if expanded[3] <= expanded[1]:
        expanded[3] = expanded[1] + 1.0
    return expanded.astype(np.int32)


def _crop_with_padding(image: np.ndarray, crop_xyxy: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in crop_xyxy.tolist()]
    crop_w = max(1, x1 - x0)
    crop_h = max(1, y1 - y0)
    canvas = np.zeros((crop_h, crop_w, image.shape[2]), dtype=image.dtype)
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(image.shape[1], x1)
    src_y1 = min(image.shape[0], y1)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        canvas[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]
    return canvas


def _remap_stage2_detection(
    detection: np.ndarray,
    crop_xyxy: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    remapped = np.asarray(detection, dtype=np.float32).copy()
    x0 = float(crop_xyxy[0])
    y0 = float(crop_xyxy[1])
    remapped[[0, 2]] += x0
    remapped[[1, 3]] += y0
    keypoints = remapped[KEYPOINT_OFFSET:].reshape(-1, 2)
    keypoints[:, 0] += x0
    keypoints[:, 1] += y0
    remapped[:4] = _clip_bbox_xyxy(remapped[:4], width=width, height=height)
    keypoints[:, 0] = np.clip(keypoints[:, 0], 0, max(width - 1, 0))
    keypoints[:, 1] = np.clip(keypoints[:, 1], 0, max(height - 1, 0))
    return remapped


def _empty_final_detection(stage1_detection: np.ndarray) -> np.ndarray:
    final_detection = np.zeros((KEYPOINT_DETECTION_DIM,), dtype=np.float32)
    final_detection[:4] = stage1_detection[:4]
    final_detection[4] = stage1_detection[4]
    return final_detection


@dataclass
class TwoStageDetection:
    final_detection: np.ndarray
    stage1_detection: np.ndarray
    stage2_detection: np.ndarray | None
    crop_bbox_xyxy: np.ndarray

    def to_dict(self) -> dict:
        payload = {
            "bbox_xyxy": [round(float(v), 2) for v in self.final_detection[:4]],
            "score": round(float(self.final_detection[4]), 6),
            "keypoints_xy": [
                [round(float(x), 2), round(float(y), 2)]
                for x, y in self.final_detection[KEYPOINT_OFFSET:].reshape(-1, 2)
            ],
            "stage1_bbox_xyxy": [round(float(v), 2) for v in self.stage1_detection[:4]],
            "stage1_score": round(float(self.stage1_detection[4]), 6),
            "crop_bbox_xyxy": [int(v) for v in self.crop_bbox_xyxy.tolist()],
        }
        if self.stage2_detection is not None:
            payload["stage2_bbox_xyxy"] = [round(float(v), 2) for v in self.stage2_detection[:4]]
            payload["stage2_score"] = round(float(self.stage2_detection[4]), 6)
        else:
            payload["stage2_bbox_xyxy"] = None
            payload["stage2_score"] = None
        return payload


class TwoStageCarPoseDetector:
    def __init__(
        self,
        bbox_checkpoint: Path | str,
        keypoint_checkpoint: Path | str,
        topk: int = 100,
        gpus: str = "0",
        bbox_dataset: str = "carfusion_kpbox_ctdet",
        keypoint_dataset: str = "carfusion_kpbox_crop_hp",
        arch: str = "dla_34",
        crop_margin: float = 0.0,
        stage1_score_thresh: float = 0.0,
        stage2_score_thresh: float = 0.0,
        max_detections: int = 50,
        final_bbox_source: str = "stage1",
    ) -> None:
        if final_bbox_source not in {"stage1", "stage2"}:
            raise ValueError("final_bbox_source must be 'stage1' or 'stage2'.")
        self.stage1_detector = make_ctdet_detector(
            checkpoint=bbox_checkpoint,
            topk=topk,
            gpus=gpus,
            dataset=bbox_dataset,
            arch=arch,
        )
        self.stage2_detector = make_multi_pose_detector(
            checkpoint=keypoint_checkpoint,
            topk=topk,
            gpus=gpus,
            dataset=keypoint_dataset,
            arch=arch,
        )
        self.crop_margin = float(crop_margin)
        self.stage1_score_thresh = float(stage1_score_thresh)
        self.stage2_score_thresh = float(stage2_score_thresh)
        self.max_detections = int(max_detections)
        self.final_bbox_source = final_bbox_source

    def run(self, image_or_path: np.ndarray | str | Path) -> list[TwoStageDetection]:
        image = _ensure_image(image_or_path)
        height, width = image.shape[:2]

        stage1_raw = _run_detector_with_safe_k(self.stage1_detector, image)["results"].get(1, [])
        stage1_detections = _sort_bbox_detections(
            ctdet_detections_to_array(stage1_raw),
            score_thresh=self.stage1_score_thresh,
            max_detections=self.max_detections,
        )

        results: list[TwoStageDetection] = []
        for stage1_detection in stage1_detections:
            stage1_detection = np.asarray(stage1_detection, dtype=np.float32).copy()
            stage1_detection[:4] = _clip_bbox_xyxy(stage1_detection[:4], width=width, height=height)
            crop_xyxy = _expand_bbox_xyxy(stage1_detection[:4], margin_ratio=self.crop_margin)
            crop_image = _crop_with_padding(image, crop_xyxy)
            if crop_image.size == 0:
                results.append(
                    TwoStageDetection(
                        final_detection=_empty_final_detection(stage1_detection),
                        stage1_detection=stage1_detection,
                        stage2_detection=None,
                        crop_bbox_xyxy=crop_xyxy,
                    )
                )
                continue

            stage2_raw = _run_detector_with_safe_k(self.stage2_detector, crop_image)["results"].get(1, [])
            stage2_detections = _sort_keypoint_detections(
                detections_to_array(stage2_raw),
                score_thresh=self.stage2_score_thresh,
            )

            if len(stage2_detections) == 0:
                final_detection = _empty_final_detection(stage1_detection)
                stage2_detection = None
            else:
                stage2_detection = _remap_stage2_detection(
                    detection=stage2_detections[0],
                    crop_xyxy=crop_xyxy,
                    width=width,
                    height=height,
                )
                final_detection = stage2_detection.copy()
                if self.final_bbox_source == "stage1":
                    final_detection[:4] = stage1_detection[:4]
                final_detection[4] = float(stage2_detection[4])

            results.append(
                TwoStageDetection(
                    final_detection=final_detection,
                    stage1_detection=stage1_detection,
                    stage2_detection=stage2_detection,
                    crop_bbox_xyxy=crop_xyxy,
                )
            )
        return results


def detections_to_final_array(detections: Iterable[TwoStageDetection]) -> np.ndarray:
    rows = [np.asarray(det.final_detection, dtype=np.float32) for det in detections]
    if not rows:
        return np.zeros((0, KEYPOINT_DETECTION_DIM), dtype=np.float32)
    return np.stack(rows, axis=0)


def serialize_two_stage_detections(detections: Iterable[TwoStageDetection]) -> list[dict]:
    return [det.to_dict() for det in detections]
