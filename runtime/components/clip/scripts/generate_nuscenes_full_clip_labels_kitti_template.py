#!/usr/bin/env python3
"""Generate nuScenes CLIP labels using the KITTI KP template projection rule.

This keeps the existing nuScenes metadata/projection pipeline, but replaces the
nuScenes-specific keypoint proxy coordinates with the exact KP_TEMPLATE defined
in generate_kitti_template_keypoints.py.

Coordinate mapping:
- KITTI template axes: x=right, y=up, z=front
- nuScenes box local axes here: x=front/length, y=left/width, z=up/height
Therefore: nusc_x = kitti_z, nusc_y = -kitti_x, nusc_z = kitti_y.
"""

from __future__ import annotations

import math

import generate_kitti_template_keypoints as kitti_mod
import generate_nuscenes_full_clip_labels as full_mod
import generate_nuscenes_keypoint_occlusion as nusc_mod


def _sign(value: float) -> float:
    if value > 0:
        return 1.0
    if value < 0:
        return -1.0
    return 0.0


def _mapped_specs() -> list[dict]:
    specs: list[dict] = []
    for name in nusc_mod.KEYPOINT_NAMES:
        kitti_x_right, kitti_y_up, kitti_z_front = kitti_mod.KP_TEMPLATE[name]
        nusc_x_front = kitti_z_front
        nusc_y_left = -kitti_x_right
        nusc_z_up = kitti_y_up
        normal = (
            _sign(nusc_x_front),
            _sign(nusc_y_left),
            _sign(nusc_z_up),
        )
        normal_norm = math.sqrt(sum(value * value for value in normal))
        if normal_norm <= 0:
            normal = (0.0, 0.0, 1.0)
        specs.append(
            {
                "name": name,
                "kind": name.split("-", 1)[0].lower(),
                "xyz": (nusc_x_front, nusc_y_left, nusc_z_up),
                "normal": normal,
            }
        )
    return specs


def _all_self_visible(keypoints_global, normals_local, ann_row, camera_center, threshold):
    return [True] * len(keypoints_global)


def main() -> None:
    nusc_mod.KEYPOINT_SPECS = _mapped_specs()
    # Match the KITTI template workflow: project all 12 template points without
    # filtering self-hidden points out of the crop visualization/label path.
    nusc_mod.self_visible_mask = _all_self_visible
    original_parse_args = full_mod.parse_args

    def parse_args_with_perception_safe_defaults():
        args = original_parse_args()
        args.use_official_eval_target_filter = True
        args.filter_invalid_occluders = True
        return args

    full_mod.parse_args = parse_args_with_perception_safe_defaults
    full_mod.main()


if __name__ == "__main__":
    main()
