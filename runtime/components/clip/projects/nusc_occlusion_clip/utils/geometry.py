from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from pyquaternion import Quaternion

from projects.nusc_occlusion_clip.data.prompt_bank import PART_LABELS

BOX_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]

PROXY_NAME_ORDER = {
    "roof": [
        "roof_front_left_occluded",
        "roof_front_right_occluded",
        "roof_rear_left_occluded",
        "roof_rear_right_occluded",
    ],
    "light": [
        "light_front_left_occluded",
        "light_front_right_occluded",
        "light_rear_left_occluded",
        "light_rear_right_occluded",
    ],
    "wheel": [
        "wheel_front_left_occluded",
        "wheel_front_right_occluded",
        "wheel_rear_left_occluded",
        "wheel_rear_right_occluded",
    ],
}


def quaternion_to_matrix(rotation: Iterable[float]) -> np.ndarray:
    return Quaternion(rotation).rotation_matrix.astype(np.float64)


def yaw_from_quaternion(rotation: Iterable[float]) -> float:
    matrix = quaternion_to_matrix(rotation)
    return math.atan2(matrix[1, 0], matrix[0, 0])


def make_local_box_corners(size_wlh: Iterable[float]) -> np.ndarray:
    width, length, height = [float(value) for value in size_wlh]
    x = length / 2.0
    y = width / 2.0
    z = height / 2.0
    return np.array(
        [
            [x, y, z],
            [x, -y, z],
            [-x, -y, z],
            [-x, y, z],
            [x, y, -z],
            [x, -y, -z],
            [-x, -y, -z],
            [-x, y, -z],
        ],
        dtype=np.float64,
    ).T


def transform_points(points: np.ndarray, rotation: np.ndarray, translation: Iterable[float]) -> np.ndarray:
    translation_array = np.asarray(list(translation), dtype=np.float64).reshape(3, 1)
    return rotation @ points + translation_array


def box_corners_global(center: Iterable[float], size_wlh: Iterable[float], rotation: Iterable[float]) -> np.ndarray:
    local_corners = make_local_box_corners(size_wlh)
    return transform_points(local_corners, quaternion_to_matrix(rotation), center)


def transform_global_points_to_camera(
    points_global: np.ndarray,
    ego_translation: Iterable[float],
    ego_rotation: Iterable[float],
    sensor_translation: Iterable[float],
    sensor_rotation: Iterable[float],
) -> np.ndarray:
    pose_rot = quaternion_to_matrix(ego_rotation)
    sensor_rot = quaternion_to_matrix(sensor_rotation)
    pose_translation = np.asarray(list(ego_translation), dtype=np.float64).reshape(3, 1)
    sensor_translation_array = np.asarray(list(sensor_translation), dtype=np.float64).reshape(3, 1)
    points_ego = pose_rot.T @ (points_global - pose_translation)
    points_cam = sensor_rot.T @ (points_ego - sensor_translation_array)
    return points_cam


def box_corners_camera(
    center: Iterable[float],
    size_wlh: Iterable[float],
    rotation: Iterable[float],
    ego_translation: Iterable[float],
    ego_rotation: Iterable[float],
    sensor_translation: Iterable[float],
    sensor_rotation: Iterable[float],
) -> np.ndarray:
    corners_global = box_corners_global(center, size_wlh, rotation)
    return transform_global_points_to_camera(
        corners_global,
        ego_translation=ego_translation,
        ego_rotation=ego_rotation,
        sensor_translation=sensor_translation,
        sensor_rotation=sensor_rotation,
    )


def center_rotation_camera(
    center: Iterable[float],
    rotation: Iterable[float],
    ego_translation: Iterable[float],
    ego_rotation: Iterable[float],
    sensor_translation: Iterable[float],
    sensor_rotation: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    pose_rot = quaternion_to_matrix(ego_rotation)
    sensor_rot = quaternion_to_matrix(sensor_rotation)
    center_array = np.asarray(list(center), dtype=np.float64)
    pose_translation = np.asarray(list(ego_translation), dtype=np.float64)
    sensor_translation_array = np.asarray(list(sensor_translation), dtype=np.float64)

    center_ego = pose_rot.T @ (center_array - pose_translation)
    center_cam = sensor_rot.T @ (center_ego - sensor_translation_array)
    box_rot_cam = sensor_rot.T @ pose_rot.T @ quaternion_to_matrix(rotation)
    return center_cam, box_rot_cam


def project_points(points_camera: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    if points_camera.shape[0] != 3:
        raise ValueError(f"Expected (3, N) points, got {points_camera.shape}")
    projected = intrinsic @ points_camera
    projected /= np.clip(projected[2:3, :], a_min=1e-6, a_max=None)
    return projected[:2, :]


def compute_2d_bbox(points_2d: np.ndarray, width: int, height: int) -> list[float] | None:
    min_x = float(np.min(points_2d[0, :]))
    min_y = float(np.min(points_2d[1, :]))
    max_x = float(np.max(points_2d[0, :]))
    max_y = float(np.max(points_2d[1, :]))
    x1 = max(0.0, min_x)
    y1 = max(0.0, min_y)
    x2 = min(float(width), max_x)
    y2 = min(float(height), max_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def bbox_area(box: list[float] | tuple[float, float, float, float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def bbox_intersection(box_a: list[float], box_b: list[float]) -> list[float] | None:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def bbox_iou(box_a: list[float], box_b: list[float]) -> tuple[float, float, list[float] | None]:
    inter = bbox_intersection(box_a, box_b)
    if inter is None:
        return 0.0, 0.0, None
    inter_area = bbox_area(inter)
    union = bbox_area(box_a) + bbox_area(box_b) - inter_area
    return (inter_area / union if union > 0 else 0.0), inter_area, inter


def remap_points_to_crop(points_xy: np.ndarray, crop_box_xyxy: list[float]) -> np.ndarray:
    offset = np.asarray([[crop_box_xyxy[0]], [crop_box_xyxy[1]]], dtype=np.float64)
    return points_xy - offset


def point_inside_box(point_xy: np.ndarray, box_xyxy: list[float]) -> bool:
    return (
        float(box_xyxy[0]) <= float(point_xy[0]) <= float(box_xyxy[2])
        and float(box_xyxy[1]) <= float(point_xy[1]) <= float(box_xyxy[3])
    )


def boundary_distance(point_xy: np.ndarray, box_xyxy: list[float]) -> float:
    return float(
        min(
            point_xy[0] - box_xyxy[0],
            point_xy[1] - box_xyxy[1],
            box_xyxy[2] - point_xy[0],
            box_xyxy[3] - point_xy[1],
        )
    )


def build_part_proxy_local_points(size_wlh: Iterable[float], proxy_cfg: dict[str, float]) -> dict[str, np.ndarray]:
    width, length, height = [float(value) for value in size_wlh]
    half_width = width / 2.0
    half_length = length / 2.0
    half_height = height / 2.0

    roof_x = half_length * float(proxy_cfg["roof_longitudinal_ratio"])
    roof_y = half_width * float(proxy_cfg["roof_lateral_ratio"])
    roof_z = half_height * float(proxy_cfg["roof_height_ratio"])

    wheel_x = half_length * float(proxy_cfg["wheel_longitudinal_ratio"])
    wheel_y = half_width * float(proxy_cfg["wheel_lateral_ratio"])
    wheel_z = -half_height + (height * float(proxy_cfg["wheel_height_ratio"]))

    light_x = half_length * float(proxy_cfg["light_longitudinal_ratio"])
    light_y = half_width * float(proxy_cfg["light_lateral_ratio"])
    light_z = -half_height + (height * float(proxy_cfg["light_height_ratio"]))

    proxies = {
        "roof_front_left_occluded": np.array([roof_x, roof_y, roof_z], dtype=np.float64),
        "roof_front_right_occluded": np.array([roof_x, -roof_y, roof_z], dtype=np.float64),
        "roof_rear_left_occluded": np.array([-roof_x, roof_y, roof_z], dtype=np.float64),
        "roof_rear_right_occluded": np.array([-roof_x, -roof_y, roof_z], dtype=np.float64),
        "light_front_left_occluded": np.array([light_x, light_y, light_z], dtype=np.float64),
        "light_front_right_occluded": np.array([light_x, -light_y, light_z], dtype=np.float64),
        "light_rear_left_occluded": np.array([-light_x, light_y, light_z], dtype=np.float64),
        "light_rear_right_occluded": np.array([-light_x, -light_y, light_z], dtype=np.float64),
        "wheel_front_left_occluded": np.array([wheel_x, wheel_y, wheel_z], dtype=np.float64),
        "wheel_front_right_occluded": np.array([wheel_x, -wheel_y, wheel_z], dtype=np.float64),
        "wheel_rear_left_occluded": np.array([-wheel_x, wheel_y, wheel_z], dtype=np.float64),
        "wheel_rear_right_occluded": np.array([-wheel_x, -wheel_y, wheel_z], dtype=np.float64),
    }
    missing = [label for label in PART_LABELS if label not in proxies]
    if missing:
        raise KeyError(f"Missing proxy definitions for labels: {missing}")
    return proxies


def build_axis_points(center_cam: np.ndarray, rotation_cam: np.ndarray, axis_length_meters: float) -> dict[str, np.ndarray]:
    axis_length = float(axis_length_meters)
    return {
        "center": center_cam,
        "front": center_cam + rotation_cam @ np.array([axis_length, 0.0, 0.0], dtype=np.float64),
        "left": center_cam + rotation_cam @ np.array([0.0, axis_length, 0.0], dtype=np.float64),
        "up": center_cam + rotation_cam @ np.array([0.0, 0.0, axis_length], dtype=np.float64),
    }

