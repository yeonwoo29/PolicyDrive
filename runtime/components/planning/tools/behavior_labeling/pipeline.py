import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from .features import (
    agent_future_local_paths,
    compute_ego_motion_features,
    final_motion_angle_deg,
    line_min_distance,
)
from .map_reasoning import MapContextBuilder
from .rules import classify_behavior_record


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def select_dry_run_indices(bundle, config: Dict) -> List[int]:
    seed_everything(config["seed"])
    target = config["dry_run"][f"num_{bundle.split}"]
    rng = random.Random(config["seed"] + (0 if bundle.split == "train" else 1))
    grouped = defaultdict(list)
    zero_ego_status = []
    short_horizon = []
    for idx, info in enumerate(bundle.infos):
        coarse_idx = int(np.argmax(np.asarray(info.get("gt_ego_fut_cmd", np.array([0, 0, 1])))))
        grouped[(coarse_idx, info["map_location"])].append(idx)
        if config["dry_run"]["force_include_zero_ego_status"] and "ego_status" in info:
            if np.all(np.isclose(np.asarray(info["ego_status"], dtype=np.float32), 0.0)):
                zero_ego_status.append(idx)
        if config["dry_run"]["force_include_short_horizon"] and "gt_ego_fut_masks" in info:
            if int(np.sum(np.asarray(info["gt_ego_fut_masks"]) > 0.5)) < len(info["gt_ego_fut_masks"]):
                short_horizon.append(idx)

    for group_indices in grouped.values():
        rng.shuffle(group_indices)

    forced = []
    zero_budget = min(len(zero_ego_status), max(8, target // 16))
    short_budget = min(len(short_horizon), max(16, target // 8))
    rng.shuffle(zero_ego_status)
    rng.shuffle(short_horizon)
    forced.extend(zero_ego_status[:zero_budget])
    for idx in short_horizon:
        if idx not in forced:
            forced.append(idx)
        if len(forced) >= zero_budget + short_budget:
            break
    forced = set(forced)

    ordered_groups = sorted(grouped.items(), key=lambda item: item[0])
    selected = []
    while len(selected) < max(0, target - len(forced)):
        progressed = False
        for _, group_indices in ordered_groups:
            if not group_indices:
                continue
            idx = group_indices.pop()
            if idx in forced or idx in selected:
                continue
            selected.append(idx)
            progressed = True
            if len(selected) >= max(0, target - len(forced)):
                break
        if not progressed:
            break

    final_indices = sorted(forced.union(selected))
    return final_indices


def select_stratified_indices(bundle, target: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for idx, info in enumerate(bundle.infos):
        coarse_idx = int(np.argmax(np.asarray(info.get("gt_ego_fut_cmd", np.array([0, 0, 1])))))
        grouped[(coarse_idx, info["map_location"])].append(idx)
    for group_indices in grouped.values():
        rng.shuffle(group_indices)
    ordered_groups = sorted(grouped.items(), key=lambda item: item[0])
    selected = []
    while len(selected) < min(target, len(bundle.infos)):
        progressed = False
        for _, group_indices in ordered_groups:
            if not group_indices:
                continue
            selected.append(group_indices.pop())
            progressed = True
            if len(selected) >= min(target, len(bundle.infos)):
                break
        if not progressed:
            break
    return sorted(selected)


def _angle_diff_deg(a: float, b: float) -> float:
    diff = abs(a - b)
    return min(diff, 360.0 - diff)


def _lead_candidate(
    info: Dict,
    features: Dict,
    map_builder: MapContextBuilder,
    config: Dict,
) -> Dict:
    thresholds = config["thresholds"]["cause"]
    boxes = np.asarray(info.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32)
    names = [str(name) for name in info.get("gt_names", [])]
    if len(boxes) == 0:
        return {"flag": False, "confidence": 0.0, "distance": None}
    global_centers = map_builder.lidar_to_global(info, boxes[:, :2])
    ego_lane_tokens = {
        token
        for token in features["lane_context"]["deduped_lane_tokens"]
        if token
    }
    best = None
    for idx, center in enumerate(boxes[:, :2]):
        if idx >= len(names) or names[idx] not in config["lead_agent_classes"]:
            continue
        forward_distance = float(center[1])
        lateral_distance = abs(float(center[0]))
        if forward_distance <= 0.0 or forward_distance > thresholds["lead_distance_max_m"]:
            continue
        lane_token = ""
        if idx < len(global_centers):
            lane_token = map_builder.nearest_lane_token(info["map_location"], global_centers[idx])
        lane_match = bool(lane_token) and lane_token in ego_lane_tokens
        if not lane_match and lateral_distance > thresholds["lead_lateral_tol_m"]:
            continue
        confidence = 0.9 if lane_match else 0.6
        if forward_distance <= thresholds["lead_distance_keep_follow_max_m"]:
            confidence += 0.05
        candidate = {
            "flag": True,
            "confidence": min(0.98, confidence),
            "distance": forward_distance,
            "lateral_distance": lateral_distance,
            "agent_index": idx,
            "agent_name": names[idx],
            "lane_token": lane_token,
            "lane_match": lane_match,
        }
        if best is None or candidate["distance"] < best["distance"]:
            best = candidate
    return best or {"flag": False, "confidence": 0.0, "distance": None}


def _crossing_conflict_candidate(
    info: Dict,
    features: Dict,
    agent_paths_local: List[np.ndarray],
    config: Dict,
) -> Dict:
    thresholds = config["thresholds"]["cause"]
    names = [str(name) for name in info.get("gt_names", [])]
    context_ok = (
        features["lane_context"]["intersection_flag"]
        or features["ped_crossing_distance_m"] <= thresholds["ped_crossing_distance_m"]
    )
    if not context_ok:
        return {"flag": False, "confidence": 0.0}
    ego_path = np.concatenate(
        [np.zeros((1, 2), dtype=np.float32), features["ego_cumulative"]],
        axis=0,
    )
    ego_angle = final_motion_angle_deg(ego_path)
    best = None
    for idx, path in enumerate(agent_paths_local):
        if idx >= len(names) or names[idx] not in config["dynamic_agent_classes"]:
            continue
        if len(path) <= 1:
            continue
        current_range = float(np.linalg.norm(path[0]))
        if current_range > thresholds["crossing_agent_range_m"]:
            continue
        min_distance = line_min_distance(ego_path, path)
        angle = final_motion_angle_deg(path)
        angle_diff = _angle_diff_deg(angle, ego_angle)
        if min_distance > thresholds["crossing_distance_m"] or angle_diff < thresholds["crossing_angle_min_deg"]:
            continue
        confidence = 0.7 + 0.2 * max(0.0, 1.0 - min_distance / thresholds["crossing_distance_m"])
        candidate = {
            "flag": True,
            "confidence": min(0.95, confidence),
            "agent_index": idx,
            "agent_name": names[idx],
            "min_distance": min_distance,
            "angle_diff_deg": angle_diff,
            "current_range_m": current_range,
        }
        if best is None or candidate["min_distance"] < best["min_distance"]:
            best = candidate
    return best or {"flag": False, "confidence": 0.0}


def _merge_conflict_candidate(
    info: Dict,
    features: Dict,
    agent_paths_local: List[np.ndarray],
    config: Dict,
) -> Dict:
    thresholds = config["thresholds"]["cause"]
    path_cfg = config["thresholds"]["path"]
    lateral_shift = float(features["lateral_shift"])
    if abs(lateral_shift) < path_cfg["lane_change_lateral_m"] or features["lane_context"]["intersection_flag"]:
        return {"flag": False, "confidence": 0.0}
    direction = -1 if lateral_shift < 0 else 1
    ego_path = np.concatenate(
        [np.zeros((1, 2), dtype=np.float32), features["ego_cumulative"]],
        axis=0,
    )
    names = [str(name) for name in info.get("gt_names", [])]
    boxes = np.asarray(info.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32)
    best = None
    for idx, path in enumerate(agent_paths_local):
        if idx >= len(names) or names[idx] not in config["dynamic_agent_classes"]:
            continue
        if idx >= len(boxes):
            continue
        center = boxes[idx, :2]
        if direction < 0 and center[0] >= -thresholds["merge_side_min_lateral_m"]:
            continue
        if direction > 0 and center[0] <= thresholds["merge_side_min_lateral_m"]:
            continue
        if abs(float(center[1])) > thresholds["merge_longitudinal_gap_m"]:
            continue
        min_distance = line_min_distance(ego_path, path)
        if min_distance > thresholds["merge_distance_m"]:
            continue
        confidence = 0.65 + 0.2 * max(0.0, 1.0 - min_distance / thresholds["merge_distance_m"])
        candidate = {
            "flag": True,
            "confidence": min(0.9, confidence),
            "agent_index": idx,
            "agent_name": names[idx],
            "min_distance": min_distance,
            "agent_center": center.tolist(),
        }
        if best is None or candidate["min_distance"] < best["min_distance"]:
            best = candidate
    return best or {"flag": False, "confidence": 0.0}


def _stopline_candidate(features: Dict, config: Dict) -> Dict:
    threshold = config["thresholds"]["cause"]["stopline_distance_m"]
    distance = float(features["stopline_distance_m"])
    if distance > threshold:
        return {"flag": False, "confidence": 0.0, "distance": distance}
    confidence = 0.7 + 0.2 * max(0.0, 1.0 - distance / max(threshold, 1e-3))
    return {
        "flag": True,
        "confidence": min(0.9, confidence),
        "distance": distance,
    }


def extract_behavior_features(
    info: Dict,
    version: str,
    dataset,
    map_builder: MapContextBuilder,
    config: Dict,
) -> Dict:
    dt_list = dataset.get_future_time_deltas(
        version,
        info["token"],
        len(info.get("gt_ego_fut_trajs", [])),
    )
    features = compute_ego_motion_features(info, dt_list, config)
    ego_path_local = np.concatenate(
        [np.zeros((1, 2), dtype=np.float32), features["ego_cumulative"]],
        axis=0,
    )
    ego_path_global = map_builder.lidar_to_global(info, ego_path_local)
    lane_context = map_builder.lane_sequence_features(info["map_location"], ego_path_global)
    lane_context["intersection_flag"] = bool(
        lane_context["intersection_flag"]
        or map_builder.intersection_flag(info["map_location"], ego_path_global)
    )
    stopline_distance_m = map_builder.stopline_distance(info["map_location"], ego_path_global)
    ped_crossing_distance_m = map_builder.ped_crossing_distance(info["map_location"], ego_path_global)
    agent_paths_local = agent_future_local_paths(info)

    features.update(
        {
            "ego_path_global": ego_path_global,
            "lane_context": lane_context,
            "stopline_distance_m": float(stopline_distance_m),
            "ped_crossing_distance_m": float(ped_crossing_distance_m),
        }
    )
    features["lead_candidate"] = _lead_candidate(info, features, map_builder, config)
    features["crossing_conflict_candidate"] = _crossing_conflict_candidate(
        info,
        features,
        agent_paths_local,
        config,
    )
    features["merge_conflict_candidate"] = _merge_conflict_candidate(
        info,
        features,
        agent_paths_local,
        config,
    )
    features["stopline_candidate"] = _stopline_candidate(features, config)
    return features


def build_label_record(
    info: Dict,
    info_index: int,
    split: str,
    version: str,
    dataset,
    map_builder: MapContextBuilder,
    config: Dict,
) -> Tuple[Dict, Dict]:
    features = extract_behavior_features(info, version, dataset, map_builder, config)
    classified = classify_behavior_record(features, config)
    scene_name = dataset.get_scene_name(version, info["scene_token"])
    record = {
        "sample_token": info["token"],
        "scene_token": info["scene_token"],
        "scene_name": scene_name,
        "timestamp": int(info["timestamp"]),
        "split": split,
        "info_index": info_index,
        "map_location": info["map_location"],
        "coarse_command_idx": features["coarse_command_idx"],
        "coarse_command_name": features["coarse_command_name"],
        "path_label": classified["path_label"],
        "speed_label": classified["speed_label"],
        "cause_label": classified["cause_label"],
        "behavior_9": classified["final_behavior"],
        "confidence_score": classified["confidence_score"],
        "low_confidence_flag": classified["low_confidence_flag"],
        "low_confidence_reason": classified["low_confidence_reason"],
        "heading_delta": features["heading_delta"],
        "signed_heading_delta": features["signed_heading_delta"],
        "lateral_shift": features["lateral_shift"],
        "longitudinal_progress": features["longitudinal_progress"],
        "speed_now": features["speed_now"],
        "future_mean_speed": features["future_mean_speed"],
        "future_end_speed": features["future_end_speed"],
        "stop_duration_estimate": features["near_zero_motion_duration"],
        "same_lane_lead_found": features["lead_candidate"]["flag"],
        "lead_distance": features["lead_candidate"].get("distance"),
        "crossing_conflict_flag": features["crossing_conflict_candidate"]["flag"],
        "merge_conflict_flag": features["merge_conflict_candidate"]["flag"],
        "stopline_proximity_flag": features["stopline_candidate"]["flag"],
        "stopline_distance_m": features["stopline_distance_m"],
        "ped_crossing_distance_m": features["ped_crossing_distance_m"],
        "intersection_flag": features["lane_context"]["intersection_flag"],
        "lane_tokens": features["lane_context"]["lane_tokens"],
        "lane_token_seq": features["lane_context"]["deduped_lane_tokens"],
        "lane_connector_seq": features["lane_context"]["lane_connector_tokens"],
        "lane_transition_evidence": features["lane_context"]["transition_pairs"],
        "map_available": features["lane_context"]["map_available"],
        "speed_source": features["speed_source"],
        "raw_cause_candidates": classified["raw_cause_candidates"],
        "triggered_rules": classified["triggered_rules"],
        "rule_trace": classified["rule_trace"],
        "valid_ego_steps": features["valid_steps"],
        "label_generation_only_fields": [
            "gt_ego_fut_trajs",
            "gt_ego_fut_masks",
            "gt_agent_fut_trajs",
            "gt_agent_fut_masks",
            "gt_ego_fut_cmd",
            "future_conflict_geometry",
        ],
        "prediction_input_candidate_fields": [
            "ego_status",
            "gt_boxes",
            "gt_names",
            "gt_velocity",
            "map_annos",
            "cams",
            "lidar2ego_rotation",
            "lidar2ego_translation",
            "ego2global_rotation",
            "ego2global_translation",
        ],
    }
    return record, features
