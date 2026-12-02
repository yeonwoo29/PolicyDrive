from pathlib import Path
from typing import Dict, Iterable, List, Sequence


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def relpath_str(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def leakage_audit_rows() -> List[Dict[str, object]]:
    return [
        {"field_name": "gt_ego_fut_trajs", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": False, "reason": "future ego supervision only", "leakage_risk": "high"},
        {"field_name": "gt_ego_fut_masks", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": False, "reason": "future horizon validity", "leakage_risk": "high"},
        {"field_name": "gt_ego_fut_cmd", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": "oracle_conditioned_only", "reason": "repo oracle command, not directly observable", "leakage_risk": "medium"},
        {"field_name": "gt_agent_fut_trajs", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": False, "reason": "future agent supervision only", "leakage_risk": "high"},
        {"field_name": "gt_agent_fut_masks", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": False, "reason": "future agent supervision only", "leakage_risk": "high"},
        {"field_name": "ego_status", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": True, "reason": "current ego CAN-like signal", "leakage_risk": "low"},
        {"field_name": "gt_boxes", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": True, "reason": "current-frame observable agent state proxy", "leakage_risk": "low"},
        {"field_name": "gt_names", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": True, "reason": "current-frame class identity", "leakage_risk": "low"},
        {"field_name": "gt_velocity", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": True, "reason": "current agent velocity proxy", "leakage_risk": "low"},
        {"field_name": "map_annos", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": True, "reason": "current local map geometry", "leakage_risk": "low"},
        {"field_name": "raw_map_topology", "exists_in_repo": True, "used_for_labeling": True, "allowed_for_prediction_input": True, "reason": "static map topology available at current time", "leakage_risk": "low"},
        {"field_name": "future_conflict_geometry", "exists_in_repo": False, "used_for_labeling": True, "allowed_for_prediction_input": False, "reason": "derived from future trajectories", "leakage_risk": "high"},
    ]


def render_leakage_audit_md(rows: List[Dict[str, object]]) -> str:
    headers = [
        "field_name",
        "exists_in_repo",
        "used_for_labeling",
        "allowed_for_prediction_input",
        "reason",
        "leakage_risk",
    ]
    table = markdown_table(headers, [[row[h] for h in headers] for row in rows])
    return "# Leakage Audit\n\n" + table + "\n"


def render_threshold_summary_md(rows: List[Dict[str, object]]) -> str:
    headers = [
        "rule_name",
        "candidate_feature",
        "candidate_threshold",
        "data_summary",
        "chosen_threshold",
        "reason",
        "conservative_or_exploratory",
        "expected_failure_mode",
        "related_figure_path",
    ]
    table = markdown_table(headers, [[row.get(h, "") for h in headers] for row in rows])
    return "# Rule Threshold Summary\n\n" + table + "\n"
