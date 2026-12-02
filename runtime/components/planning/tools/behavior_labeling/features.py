import math
from typing import Dict, List, Sequence

import numpy as np
from shapely.geometry import LineString

from .constants import COARSE_COMMAND_LABELS


def cumulative_traj(offsets: np.ndarray, valid_steps: int = None) -> np.ndarray:
    offsets = np.asarray(offsets, dtype=np.float32)
    if valid_steps is not None:
        offsets = offsets[:valid_steps]
    if offsets.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.cumsum(offsets, axis=0)


def valid_steps_from_mask(mask: np.ndarray) -> int:
    if mask is None:
        return 0
    return int(np.sum(np.asarray(mask) > 0.5))


def ensure_dt(dt_list: Sequence[float], valid_steps: int, default_dt: float) -> np.ndarray:
    dt_list = list(dt_list[:valid_steps])
    while len(dt_list) < valid_steps:
        dt_list.append(default_dt)
    return np.asarray(dt_list, dtype=np.float32)


def displacement_angle_deg(point_xy: np.ndarray) -> float:
    if len(point_xy) == 0:
        return 0.0
    return math.degrees(math.atan2(float(point_xy[0]), max(float(point_xy[1]), 1e-6)))


def step_heading_deg(step_xy: np.ndarray) -> float:
    return math.degrees(math.atan2(float(step_xy[0]), max(float(step_xy[1]), 1e-6)))


def compute_ego_motion_features(info: Dict, dt_list: Sequence[float], config: Dict) -> Dict:
    valid_steps = valid_steps_from_mask(info.get("gt_ego_fut_masks"))
    ego_offsets = np.asarray(info.get("gt_ego_fut_trajs", np.zeros((0, 2))), dtype=np.float32)
    ego_offsets = ego_offsets[:valid_steps]
    ego_cum = cumulative_traj(ego_offsets)
    dts = ensure_dt(dt_list, valid_steps, config["default_step_seconds"])
    step_speeds = (
        np.linalg.norm(ego_offsets, axis=1) / np.clip(dts, 1e-3, None)
        if valid_steps > 0
        else np.zeros((0,), dtype=np.float32)
    )
    speed_source = "ego_status"
    ego_status = np.asarray(info.get("ego_status", np.zeros((10,), dtype=np.float32)), dtype=np.float32)
    zero_ego_status = "ego_status" in info and np.all(np.isclose(ego_status, 0.0))
    if "ego_status" not in info:
        speed_now = float(step_speeds[0]) if len(step_speeds) else 0.0
        speed_source = "derived_no_ego_status"
    elif zero_ego_status:
        speed_now = float(step_speeds[0]) if len(step_speeds) else 0.0
        speed_source = "derived_zero_ego_status"
    else:
        speed_now = float(np.linalg.norm(ego_status[6:9]))
    total_displacement = float(np.linalg.norm(ego_cum[-1])) if len(ego_cum) else 0.0
    short_steps = min(2, len(ego_cum))
    short_displacement = float(np.linalg.norm(ego_cum[short_steps - 1])) if short_steps else 0.0
    final_point = ego_cum[-1] if len(ego_cum) else np.zeros((2,), dtype=np.float32)
    final_step = ego_offsets[-1] if len(ego_offsets) else np.zeros((2,), dtype=np.float32)
    signed_heading_delta = displacement_angle_deg(final_point)
    final_step_heading = step_heading_deg(final_step)
    near_zero_threshold = config["thresholds"]["speed"]["stop_speed_mps"]
    near_zero_motion_duration = float(np.sum(dts[step_speeds <= near_zero_threshold]))
    min_speed = float(step_speeds.min()) if len(step_speeds) else 0.0
    restart_after_stop = bool(
        len(step_speeds) >= 3
        and min_speed <= near_zero_threshold
        and float(step_speeds[-1]) > config["thresholds"]["speed"]["creep_speed_mps"]
    )
    coarse_idx = int(np.argmax(np.asarray(info.get("gt_ego_fut_cmd", np.array([0, 0, 1])))))
    return {
        "valid_steps": valid_steps,
        "dt_list": dts.tolist(),
        "ego_offsets": ego_offsets,
        "ego_cumulative": ego_cum,
        "step_speeds": step_speeds,
        "speed_now": speed_now,
        "speed_source": speed_source,
        "zero_ego_status": zero_ego_status,
        "future_mean_speed": float(step_speeds.mean()) if len(step_speeds) else 0.0,
        "future_end_speed": float(step_speeds[-1]) if len(step_speeds) else 0.0,
        "total_displacement": total_displacement,
        "short_displacement": short_displacement,
        "heading_delta": final_step_heading,
        "signed_heading_delta": signed_heading_delta,
        "lateral_shift": float(final_point[0]) if len(final_point) else 0.0,
        "longitudinal_progress": float(final_point[1]) if len(final_point) else 0.0,
        "near_zero_motion_duration": near_zero_motion_duration,
        "restart_after_stop": restart_after_stop,
        "min_future_speed": min_speed,
        "coarse_command_idx": coarse_idx,
        "coarse_command_name": COARSE_COMMAND_LABELS[coarse_idx],
    }


def agent_future_local_paths(info: Dict) -> List[np.ndarray]:
    boxes = np.asarray(info.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32)
    agent_offsets = np.asarray(info.get("gt_agent_fut_trajs", np.zeros((0, 0, 2))), dtype=np.float32)
    agent_masks = np.asarray(info.get("gt_agent_fut_masks", np.zeros((0, 0))), dtype=np.float32)
    local_paths: List[np.ndarray] = []
    for idx in range(len(boxes)):
        center = boxes[idx, :2]
        valid_steps = valid_steps_from_mask(agent_masks[idx]) if idx < len(agent_masks) else 0
        cumulative = cumulative_traj(agent_offsets[idx], valid_steps)
        if len(cumulative):
            path = np.concatenate([center[None, :], center[None, :] + cumulative], axis=0)
        else:
            path = center[None, :]
        local_paths.append(path.astype(np.float32))
    return local_paths


def line_min_distance(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) <= 1 or len(b) <= 1:
        return float("inf")
    return float(LineString(a).distance(LineString(b)))


def final_motion_angle_deg(path_xy: np.ndarray) -> float:
    if len(path_xy) <= 1:
        return 0.0
    delta = path_xy[-1] - path_xy[0]
    return displacement_angle_deg(delta)


def flatten_feature_row(record: Dict) -> Dict:
    flat = {}
    for key, value in record.items():
        if isinstance(value, (list, dict, np.ndarray)):
            continue
        flat[key] = value
    return flat
