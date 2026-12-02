from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from projects.nusc_occlusion_clip.utils.geometry import BOX_EDGES, boundary_distance, point_inside_box


def build_disk_offsets(radius_px: int, step: int = 1) -> np.ndarray:
    offsets = []
    radius = max(1, int(radius_px))
    stride = max(1, int(step))
    for dy in range(-radius, radius + 1, stride):
        for dx in range(-radius, radius + 1, stride):
            if dx * dx + dy * dy <= radius * radius:
                offsets.append([dx, dy])
    return np.asarray(offsets, dtype=np.float64)


def polygon_from_box_corners(points_xy: np.ndarray) -> np.ndarray | None:
    if points_xy.shape[1] < 3:
        return None
    points = np.ascontiguousarray(points_xy.T.astype(np.float32))
    hull = cv2.convexHull(points)
    if hull.shape[0] < 3:
        return None
    return hull.reshape(-1, 2).astype(np.float64)


def point_in_polygon(point_xy: np.ndarray, polygon_xy: np.ndarray | None) -> bool:
    if polygon_xy is None or polygon_xy.shape[0] < 3:
        return False
    return cv2.pointPolygonTest(polygon_xy.astype(np.float32), (float(point_xy[0]), float(point_xy[1])), False) >= 0


def coverage_ratio_for_proxy_disk(
    center_xy: np.ndarray,
    polygon_xy: np.ndarray | None,
    box_xyxy: list[float],
    disk_offsets: np.ndarray,
) -> float:
    if polygon_xy is None and box_xyxy is None:
        return 0.0
    covered = 0
    for offset in disk_offsets:
        point = center_xy + offset
        if polygon_xy is not None:
            inside = point_in_polygon(point, polygon_xy)
        else:
            inside = point_inside_box(point, box_xyxy)
        covered += int(inside)
    return covered / max(1, len(disk_offsets))


def proxy_boundary_status(
    point_xy: np.ndarray,
    crop_box_xyxy: list[float],
    image_box_xyxy: list[float],
    boundary_margin_px: float,
    ignore_margin_px: float,
) -> tuple[str, str]:
    if (
        point_xy[0] < image_box_xyxy[0] - ignore_margin_px
        or point_xy[1] < image_box_xyxy[1] - ignore_margin_px
        or point_xy[0] > image_box_xyxy[2] + ignore_margin_px
        or point_xy[1] > image_box_xyxy[3] + ignore_margin_px
    ):
        return "ignore", "projection_outside_image_margin"

    if not point_inside_box(point_xy, image_box_xyxy):
        return "positive", "outside_image_bounds"

    if boundary_distance(point_xy, image_box_xyxy) <= boundary_margin_px:
        return "positive", "near_image_boundary"

    if not point_inside_box(point_xy, crop_box_xyxy):
        return "positive", "outside_crop_bounds"

    if boundary_distance(point_xy, crop_box_xyxy) <= boundary_margin_px:
        return "positive", "near_crop_boundary"

    return "pending", "inside_crop"


def draw_projected_box(image: np.ndarray, corners_xy: np.ndarray | None, color: tuple[int, int, int], thickness: int = 2) -> np.ndarray:
    if corners_xy is None or corners_xy.shape != (2, 8):
        return image
    for start_idx, end_idx in BOX_EDGES:
        start = (int(round(corners_xy[0, start_idx])), int(round(corners_xy[1, start_idx])))
        end = (int(round(corners_xy[0, end_idx])), int(round(corners_xy[1, end_idx])))
        cv2.line(image, start, end, color, thickness, cv2.LINE_AA)
    return image


def draw_bbox(image: np.ndarray, box_xyxy: list[float], color: tuple[int, int, int], thickness: int = 2) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(value)) for value in box_xyxy]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    return image


def draw_proxy_points(
    image: np.ndarray,
    proxy_points: dict[str, dict[str, Any]],
    active_labels: list[str],
    ignored_labels: list[str],
) -> np.ndarray:
    for label, payload in proxy_points.items():
        if payload.get("image_point_xy") is None:
            continue
        point_xy = payload["image_point_xy"]
        if label in active_labels:
            color = (0, 0, 255)
        elif label in ignored_labels:
            color = (0, 255, 255)
        else:
            color = (0, 255, 0)
        cv2.circle(image, (int(round(point_xy[0])), int(round(point_xy[1]))), 5, color, -1, cv2.LINE_AA)
    return image


def draw_axes(image: np.ndarray, axes_points: dict[str, np.ndarray], colors: dict[str, tuple[int, int, int]]) -> np.ndarray:
    center = axes_points.get("center")
    if center is None:
        return image
    center_px = (int(round(center[0])), int(round(center[1])))
    for name in ("front", "left", "up"):
        point = axes_points.get(name)
        if point is None:
            continue
        cv2.arrowedLine(
            image,
            center_px,
            (int(round(point[0])), int(round(point[1]))),
            colors[name],
            2,
            cv2.LINE_AA,
            tipLength=0.12,
        )
    return image

