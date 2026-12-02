from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
DET2D_SRC = REPO_ROOT / "2ddet" / "src"
DEFAULT_ANN_DIR = REPO_ROOT / "annotations"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "weights"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

KEYPOINT_NAMES = [
    "rear_left_wheel",
    "rear_right_wheel",
    "front_left_wheel",
    "front_right_wheel",
    "rear_left_light",
    "rear_right_light",
    "front_left_light",
    "front_right_light",
    "rear_left_roof",
    "rear_right_roof",
    "front_left_roof",
    "front_right_roof",
]

KEYPOINT_GROUPS = [
    "wheel",
    "wheel",
    "wheel",
    "wheel",
    "light",
    "light",
    "light",
    "light",
    "roof",
    "roof",
    "roof",
    "roof",
]

GROUP_COLORS = {
    "wheel": (0, 180, 0),
    "light": (0, 120, 255),
    "roof": (40, 40, 220),
}


def resolve_path(path: Path | str) -> Path:
    return Path(path).expanduser().resolve()


def ensure_dir(path: Path | str) -> Path:
    directory = resolve_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def build_detector2d_command(script_name: str, extra_args: Sequence[str]) -> List[str]:
    return [sys.executable, str(DET2D_SRC / script_name), *extra_args]


def run_detector2d_command(script_name: str, extra_args: Sequence[str]) -> None:
    command = build_detector2d_command(script_name, extra_args)
    subprocess.run(command, cwd=str(REPO_ROOT), check=True)


def setup_detector2d():
    if str(DET2D_SRC) not in sys.path:
        sys.path.insert(0, str(DET2D_SRC))
    import _init_paths  # noqa: F401
    from detectors.detector_factory import detector_factory
    from opts import opts

    return opts, detector_factory


def make_detector(
    checkpoint: Path | str,
    topk: int = 100,
    gpus: str = "0",
    dataset: str = "carfusion_crop_hp",
    arch: str = "dla_34",
    task: str = "multi_pose",
):
    opts_cls, detector_factory = setup_detector2d()
    checkpoint = resolve_path(checkpoint)
    opt = opts_cls().init(
        [
            task,
            "--dataset",
            dataset,
            "--arch",
            arch,
            "--load_model",
            str(checkpoint),
            "--gpus",
            gpus,
            "--keep_res",
            "--K",
            str(topk),
        ]
    )
    opt.debug = 0
    return detector_factory[opt.task](opt)


def make_multi_pose_detector(
    checkpoint: Path | str,
    topk: int = 100,
    gpus: str = "0",
    dataset: str = "carfusion_crop_hp",
    arch: str = "dla_34",
):
    return make_detector(
        checkpoint=checkpoint,
        topk=topk,
        gpus=gpus,
        dataset=dataset,
        arch=arch,
        task="multi_pose",
    )


def make_ctdet_detector(
    checkpoint: Path | str,
    topk: int = 100,
    gpus: str = "0",
    dataset: str = "carfusion_kpbox_ctdet",
    arch: str = "dla_34",
):
    return make_detector(
        checkpoint=checkpoint,
        topk=topk,
        gpus=gpus,
        dataset=dataset,
        arch=arch,
        task="ctdet",
    )


def iter_images(image_root: Path | str, recursive: bool = True) -> Iterable[Path]:
    image_root = resolve_path(image_root)
    iterator = image_root.rglob("*") if recursive else image_root.glob("*")
    for path in sorted(iterator):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def load_image_list(path: Path | str) -> list[str]:
    path = resolve_path(path)
    entries: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                entries.append(line.replace("\\", "/"))
    return entries


def detections_to_array(raw_detections) -> np.ndarray:
    if len(raw_detections) == 0:
        return np.zeros((0, 29), dtype=np.float32)
    return np.asarray(raw_detections, dtype=np.float32).reshape(-1, 29)


def ctdet_detections_to_array(raw_detections) -> np.ndarray:
    if len(raw_detections) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    return np.asarray(raw_detections, dtype=np.float32).reshape(-1, 5)


def select_top_detection(detections: np.ndarray) -> np.ndarray:
    if len(detections) == 0:
        return np.zeros((0, 29), dtype=np.float32)
    best_idx = int(np.argmax(detections[:, 4]))
    return detections[best_idx : best_idx + 1]


def serialize_detections(detections: np.ndarray) -> list[dict]:
    payload = []
    for det in detections:
        payload.append(
            {
                "bbox_xyxy": [round(float(v), 2) for v in det[:4]],
                "score": round(float(det[4]), 6),
                "keypoints_xy": [
                    [round(float(x), 2), round(float(y), 2)]
                    for x, y in det[5:].reshape(-1, 2)
                ],
            }
        )
    return payload


def draw_detections(image: np.ndarray, detections: np.ndarray, score_thresh: float = 0.0) -> np.ndarray:
    canvas = image.copy()
    for det in detections:
        if float(det[4]) < score_thresh:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in det[:4]]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 220, 0), 2)
        cv2.putText(
            canvas,
            f"{float(det[4]):.2f}",
            (x0, max(y0 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )
        for idx, (px, py) in enumerate(det[5:].reshape(-1, 2)):
            if float(px) <= 0.0 and float(py) <= 0.0:
                continue
            color = GROUP_COLORS[KEYPOINT_GROUPS[idx]]
            cv2.circle(canvas, (int(round(px)), int(round(py))), 3, color, -1)
            cv2.putText(
                canvas,
                str(idx),
                (int(round(px)) + 3, int(round(py)) - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )
    return canvas


def draw_bbox_detections(image: np.ndarray, detections: np.ndarray, score_thresh: float = 0.0) -> np.ndarray:
    canvas = image.copy()
    for det in detections:
        if float(det[4]) < score_thresh:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in det[:4]]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 220, 0), 2)
        cv2.putText(
            canvas,
            f"{float(det[4]):.2f}",
            (x0, max(y0 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def load_prediction_records(path: Path | str) -> list[dict]:
    path = resolve_path(path)
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
