from __future__ import annotations

import numpy as np
from pyquaternion import Quaternion

from projects.nusc_occlusion_clip.utils.geometry import (
    bbox_iou,
    build_part_proxy_local_points,
    project_points,
    quaternion_to_matrix,
    remap_points_to_crop,
    yaw_from_quaternion,
)


def test_orientation_decoding_and_yaw():
    quat = Quaternion(axis=[0, 0, 1], radians=np.pi / 2)
    matrix = quaternion_to_matrix(quat.elements)
    assert np.allclose(matrix[:2, :2], np.array([[0.0, -1.0], [1.0, 0.0]]), atol=1e-6)
    assert np.isclose(yaw_from_quaternion(quat.elements), np.pi / 2, atol=1e-6)


def test_project_points_and_crop_remap():
    intrinsic = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    points_cam = np.array([[1.0, 2.0], [0.0, 0.0], [10.0, 10.0]])
    projected = project_points(points_cam, intrinsic)
    assert np.allclose(projected[:, 0], np.array([60.0, 40.0]))
    remapped = remap_points_to_crop(projected[:, :1], [50.0, 30.0, 150.0, 130.0])
    assert np.allclose(remapped[:, 0], np.array([10.0, 10.0]))


def test_part_proxy_generation_and_iou():
    proxies = build_part_proxy_local_points(
        size_wlh=[2.0, 4.0, 1.5],
        proxy_cfg={
            "roof_longitudinal_ratio": 0.8,
            "roof_lateral_ratio": 0.8,
            "roof_height_ratio": 1.0,
            "wheel_longitudinal_ratio": 0.75,
            "wheel_lateral_ratio": 0.85,
            "wheel_height_ratio": 0.1,
            "light_longitudinal_ratio": 0.9,
            "light_lateral_ratio": 0.75,
            "light_height_ratio": 0.35,
        },
    )
    assert proxies["roof_front_left_occluded"][0] > 0
    assert proxies["roof_front_left_occluded"][1] > 0
    assert proxies["roof_rear_right_occluded"][0] < 0
    assert proxies["roof_rear_right_occluded"][1] < 0

    iou, inter_area, inter_box = bbox_iou([0, 0, 10, 10], [5, 5, 15, 15])
    assert np.isclose(iou, 25 / 175)
    assert inter_area == 25
    assert inter_box == [5.0, 5.0, 10.0, 10.0]

