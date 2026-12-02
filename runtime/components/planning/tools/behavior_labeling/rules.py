from typing import Dict, List, Tuple

from .constants import FINAL_BEHAVIOR_PRIORITY


def _append_trace(trace: List[str], message: str) -> None:
    trace.append(message)


def classify_path(features: Dict, config: Dict) -> Tuple[str, List[str], List[str], float]:
    thresholds = config["thresholds"]["path"]
    trace: List[str] = []
    low_conf: List[str] = []
    signed_heading = float(features["signed_heading_delta"])
    abs_heading = abs(signed_heading)
    lateral_shift = float(features["lateral_shift"])
    longitudinal_progress = float(features["longitudinal_progress"])
    lane_ctx = features["lane_context"]
    has_connector = bool(lane_ctx["lane_connector_tokens"])
    has_transition = bool(lane_ctx["has_lane_transition"])
    intersection_flag = bool(lane_ctx["intersection_flag"])
    map_available = bool(lane_ctx["map_available"])

    if (
        signed_heading <= -thresholds["turn_heading_deg"]
        and longitudinal_progress >= thresholds["turn_min_progress_m"]
        and abs(lateral_shift) >= thresholds["turn_min_lateral_m"]
        and (intersection_flag or has_connector)
    ):
        _append_trace(trace, "PATH turn_left: heading/intersection criteria met")
        return "turn_left", trace, low_conf, 0.95

    if (
        signed_heading >= thresholds["turn_heading_deg"]
        and longitudinal_progress >= thresholds["turn_min_progress_m"]
        and abs(lateral_shift) >= thresholds["turn_min_lateral_m"]
        and (intersection_flag or has_connector)
    ):
        _append_trace(trace, "PATH turn_right: heading/intersection criteria met")
        return "turn_right", trace, low_conf, 0.95

    if (
        lateral_shift <= -thresholds["lane_change_lateral_m"]
        and longitudinal_progress >= thresholds["lane_change_min_progress_m"]
        and abs_heading <= thresholds["lane_change_max_heading_deg"]
        and has_transition
        and not intersection_flag
    ):
        _append_trace(trace, "PATH lane_change_left: lateral/transition criteria met")
        return "lane_change_left", trace, low_conf, 0.9

    if (
        lateral_shift >= thresholds["lane_change_lateral_m"]
        and longitudinal_progress >= thresholds["lane_change_min_progress_m"]
        and abs_heading <= thresholds["lane_change_max_heading_deg"]
        and has_transition
        and not intersection_flag
    ):
        _append_trace(trace, "PATH lane_change_right: lateral/transition criteria met")
        return "lane_change_right", trace, low_conf, 0.9

    if abs(lateral_shift) > thresholds["keep_max_abs_lateral_m"] and not map_available:
        low_conf.append("path_map_unavailable")
    elif abs(lateral_shift) > thresholds["lane_change_lateral_m"] and not has_transition and not intersection_flag:
        low_conf.append("path_transition_missing")

    _append_trace(trace, "PATH keep: no turn/lane-change rule fired")
    return "keep", trace, low_conf, 0.8


def classify_speed(features: Dict, config: Dict) -> Tuple[str, List[str], List[str], float]:
    thresholds = config["thresholds"]["speed"]
    trace: List[str] = []
    low_conf: List[str] = []
    speed_now = float(features["speed_now"])
    mean_speed = float(features["future_mean_speed"])
    end_speed = float(features["future_end_speed"])
    stop_duration = float(features["near_zero_motion_duration"])
    total_progress = float(features["longitudinal_progress"])
    speed_delta = end_speed - speed_now

    if (
        stop_duration >= thresholds["stop_min_duration_s"]
        and mean_speed <= thresholds["stop_speed_mps"]
        and total_progress <= thresholds["stop_progress_max_m"]
    ):
        _append_trace(trace, "SPEED stop: sustained near-zero speed")
        return "stop", trace, low_conf, 0.95

    if (
        mean_speed <= thresholds["creep_speed_mps"]
        and total_progress <= thresholds["creep_progress_max_m"]
        and total_progress > thresholds["stop_progress_max_m"]
    ):
        _append_trace(trace, "SPEED creep: low-speed rolling motion")
        return "creep", trace, low_conf, 0.9

    if (
        speed_delta <= -thresholds["slow_down_delta_mps"]
        or (speed_now > 0 and (speed_now - end_speed) / max(speed_now, 1e-3) >= thresholds["slow_ratio"])
    ):
        _append_trace(trace, "SPEED slow_down: meaningful speed decrease")
        return "slow_down", trace, low_conf, 0.82

    if (
        speed_delta >= thresholds["speed_up_delta_mps"]
        or (speed_now > 0 and (end_speed - speed_now) / max(speed_now, 1e-3) >= thresholds["speed_up_ratio"])
    ):
        _append_trace(trace, "SPEED speed_up: meaningful speed increase")
        return "speed_up", trace, low_conf, 0.82

    if features["speed_source"] != "ego_status":
        low_conf.append("speed_now_derived")
    _append_trace(trace, "SPEED maintain: no stop/creep/accel rule fired")
    return "maintain", trace, low_conf, 0.8


def classify_cause(
    features: Dict,
    path_label: str,
    speed_label: str,
    config: Dict,
) -> Tuple[str, List[Dict], List[str], float]:
    precedence = config["precedence"]["cause"]
    trace: List[str] = []
    candidates = []

    if features["lead_candidate"]["flag"]:
        candidates.append(
            {
                "cause": "lead",
                "confidence": features["lead_candidate"]["confidence"],
                "evidence": features["lead_candidate"],
            }
        )
        trace.append("CAUSE lead candidate: same-lane lead detected")

    if features["crossing_conflict_candidate"]["flag"]:
        candidates.append(
            {
                "cause": "crossing_conflict",
                "confidence": features["crossing_conflict_candidate"]["confidence"],
                "evidence": features["crossing_conflict_candidate"],
            }
        )
        trace.append("CAUSE crossing_conflict candidate: path conflict in intersection/crosswalk context")

    if path_label in {"lane_change_left", "lane_change_right"} and features["merge_conflict_candidate"]["flag"]:
        candidates.append(
            {
                "cause": "merge_conflict",
                "confidence": features["merge_conflict_candidate"]["confidence"],
                "evidence": features["merge_conflict_candidate"],
            }
        )
        trace.append("CAUSE merge_conflict candidate: target-lane gap conflict")

    if speed_label in {"stop", "creep"} and features["stopline_candidate"]["flag"]:
        candidates.append(
            {
                "cause": "stopline_rule",
                "confidence": features["stopline_candidate"]["confidence"],
                "evidence": features["stopline_candidate"],
            }
        )
        trace.append("CAUSE stopline_rule candidate: stop/creep near stop line")

    if not candidates:
        trace.append("CAUSE none: no cause candidate met conservative threshold")
        return "none", [], trace, 0.8

    candidates_sorted = sorted(
        candidates,
        key=lambda item: (precedence.index(item["cause"]), -float(item["confidence"])),
    )
    chosen = candidates_sorted[0]
    return chosen["cause"], candidates_sorted, trace, float(chosen["confidence"])


def collapse_final_behavior(path_label: str, speed_label: str, cause_label: str) -> str:
    candidates = set()
    if cause_label in {"crossing_conflict", "merge_conflict"} and speed_label in {"slow_down", "stop", "creep"}:
        candidates.add("yield")
    if path_label == "keep" and cause_label == "lead":
        candidates.add("keep_follow")
    if speed_label == "creep" and cause_label not in {"crossing_conflict", "merge_conflict", "lead"}:
        candidates.add("stop_creep")
    if speed_label == "stop" and cause_label not in {"crossing_conflict", "merge_conflict", "lead"}:
        candidates.add("stop")
    if path_label == "turn_left":
        candidates.add("turn_left")
    if path_label == "turn_right":
        candidates.add("turn_right")
    if path_label == "lane_change_left":
        candidates.add("lane_change_left")
    if path_label == "lane_change_right":
        candidates.add("lane_change_right")
    if path_label == "keep" and cause_label == "none" and speed_label not in {"stop", "creep"}:
        candidates.add("go_straight")
    for label in FINAL_BEHAVIOR_PRIORITY:
        if label in candidates:
            return label
    return "go_straight"


def classify_behavior_record(features: Dict, config: Dict) -> Dict:
    path_label, path_trace, path_low_conf, _ = classify_path(features, config)
    speed_label, speed_trace, speed_low_conf, _ = classify_speed(features, config)
    cause_label, raw_candidates, cause_trace, _ = classify_cause(
        features,
        path_label,
        speed_label,
        config,
    )
    final_behavior = collapse_final_behavior(path_label, speed_label, cause_label)

    confidence_cfg = config["thresholds"]["confidence"]
    confidence = confidence_cfg["default_confidence"]
    low_conf_reasons: List[str] = []
    low_conf_reasons.extend(path_low_conf)
    low_conf_reasons.extend(speed_low_conf)

    if len(raw_candidates) > 1:
        confidence -= confidence_cfg["ambiguous_cause_penalty"]
        low_conf_reasons.append("multiple_cause_candidates")
    if not features["lane_context"]["map_available"]:
        confidence -= confidence_cfg["missing_map_penalty"]
        low_conf_reasons.append("map_unavailable")
    if features["speed_source"] != "ego_status":
        confidence -= confidence_cfg["missing_speed_penalty"]
        low_conf_reasons.append(features["speed_source"])
    if features["valid_steps"] < confidence_cfg["short_horizon_steps"]:
        confidence -= confidence_cfg["short_horizon_penalty"]
        low_conf_reasons.append("short_horizon")
    if features["zero_ego_status"]:
        confidence -= confidence_cfg["zero_ego_status_penalty"]
        low_conf_reasons.append("zero_ego_status")
    confidence = max(confidence_cfg["minimum_confidence"], min(0.99, confidence))

    return {
        "path_label": path_label,
        "speed_label": speed_label,
        "cause_label": cause_label,
        "final_behavior": final_behavior,
        "confidence_score": confidence,
        "low_confidence_flag": bool(low_conf_reasons or confidence < 0.6),
        "low_confidence_reason": sorted(set(low_conf_reasons)),
        "raw_cause_candidates": raw_candidates,
        "triggered_rules": path_trace + speed_trace + cause_trace,
        "rule_trace": {
            "path": path_trace,
            "speed": speed_trace,
            "cause": cause_trace,
        },
    }
