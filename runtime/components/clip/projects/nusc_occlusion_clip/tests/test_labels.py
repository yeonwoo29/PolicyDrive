from __future__ import annotations

import numpy as np

from projects.nusc_occlusion_clip.data.prompt_bank import ALL_LABELS, build_prompt_bank
from projects.nusc_occlusion_clip.utils.projection import build_disk_offsets, coverage_ratio_for_proxy_disk, proxy_boundary_status


def test_prompt_bank_generation():
    bank = build_prompt_bank()
    assert bank.label_names == ALL_LABELS
    assert len(bank.positive_prompts_by_label["roof_front_left_occluded"]) >= 4
    assert len(bank.negative_prompts_by_label["roof_front_left_occluded"]) >= 4
    assert "no occlusion" in bank.positive_prompts_by_label["no_occlusion"][0]


def test_boundary_mapping_and_ignore_logic():
    status, reason = proxy_boundary_status(
        point_xy=np.array([-20.0, 30.0]),
        crop_box_xyxy=[0.0, 0.0, 100.0, 100.0],
        image_box_xyxy=[0.0, 0.0, 1600.0, 900.0],
        boundary_margin_px=4.0,
        ignore_margin_px=12.0,
    )
    assert status == "ignore"
    assert reason == "projection_outside_image_margin"

    status, reason = proxy_boundary_status(
        point_xy=np.array([1.5, 30.0]),
        crop_box_xyxy=[0.0, 0.0, 100.0, 100.0],
        image_box_xyxy=[0.0, 0.0, 1600.0, 900.0],
        boundary_margin_px=4.0,
        ignore_margin_px=12.0,
    )
    assert status == "positive"
    assert "boundary" in reason


def test_disk_coverage():
    disk = build_disk_offsets(radius_px=3, step=1)
    square = np.array([[10, 10], [20, 10], [20, 20], [10, 20]], dtype=np.float64)
    coverage = coverage_ratio_for_proxy_disk(
        center_xy=np.array([15.0, 15.0]),
        polygon_xy=square,
        box_xyxy=[10.0, 10.0, 20.0, 20.0],
        disk_offsets=disk,
    )
    assert coverage > 0.95
