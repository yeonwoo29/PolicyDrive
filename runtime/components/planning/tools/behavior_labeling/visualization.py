from io import BytesIO
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners

from .constants import CAMERA_ORDER


MAP_COLORS = {
    0: "#55c667",
    1: "#7f7f7f",
    2: "#1f1f1f",
}


def _read_image(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image)


def build_camera_montage(info: Dict, dataset, text_scale: float = 0.65) -> np.ndarray:
    rendered = []
    for cam_name in CAMERA_ORDER:
        cam_info = info["cams"][cam_name]
        path = dataset.resolve_camera_path(cam_info["data_path"])
        image = _read_image(path)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.putText(
            image,
            cam_name,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            cam_name,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        rendered.append(cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA))
    top = cv2.hconcat(rendered[:3])
    bottom = cv2.hconcat(rendered[3:])
    return cv2.vconcat([top, bottom])


def _draw_agent_boxes(ax, info: Dict, max_boxes: int = 24) -> None:
    boxes = np.asarray(info.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32)
    names = [str(name) for name in info.get("gt_names", [])]
    corners = box3d_to_corners(boxes) if len(boxes) else np.zeros((0, 8, 3))
    for idx in range(min(len(boxes), max_boxes)):
        color = "#3a86ff" if idx < len(names) and names[idx] in {"car", "truck", "bus", "trailer"} else "#999999"
        xy = corners[idx, [0, 3, 7, 4, 0], :2]
        ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=1.2, alpha=0.85)


def _draw_agent_path(ax, path_xy: np.ndarray, color: str, linewidth: float = 2.0) -> None:
    if len(path_xy) <= 1:
        return
    ax.plot(path_xy[:, 0], path_xy[:, 1], color=color, linewidth=linewidth, alpha=0.9)
    ax.scatter(path_xy[0, 0], path_xy[0, 1], s=16, color=color)


def build_bev_panel(
    info: Dict,
    record: Dict,
    features: Dict,
    agent_paths_local: List[np.ndarray],
    max_agent_boxes: int = 24,
) -> np.ndarray:
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("#f8f7f2")
    ax.set_xlim(-20, 20)
    ax.set_ylim(-10, 40)
    ax.set_aspect("equal")
    ax.set_xlabel("lateral (m)")
    ax.set_ylabel("forward (m)")
    ax.grid(alpha=0.15)

    map_annos = info.get("map_annos", {})
    for label, lines in map_annos.items():
        for line in lines:
            line = np.asarray(line)
            if len(line) < 2:
                continue
            ax.plot(line[:, 0], line[:, 1], color=MAP_COLORS.get(int(label), "#444444"), linewidth=1.0, alpha=0.85)

    _draw_agent_boxes(ax, info, max_boxes=max_agent_boxes)

    ego_path = np.concatenate([np.zeros((1, 2)), features["ego_cumulative"]], axis=0)
    ax.plot(ego_path[:, 0], ego_path[:, 1], color="#d00000", linewidth=3.0, marker="o", markersize=3)

    lead_idx = features["lead_candidate"].get("agent_index")
    crossing_idx = features["crossing_conflict_candidate"].get("agent_index")
    merge_idx = features["merge_conflict_candidate"].get("agent_index")
    for idx in {lead_idx, crossing_idx, merge_idx}:
        if idx is None:
            continue
        if idx >= len(agent_paths_local):
            continue
        color = "#ff006e"
        if idx == lead_idx:
            color = "#fb5607"
        elif idx == crossing_idx:
            color = "#8338ec"
        elif idx == merge_idx:
            color = "#3a86ff"
        _draw_agent_path(ax, agent_paths_local[idx], color=color, linewidth=2.4)

    summary_lines = [
        f"sample: {record['sample_token'][:8]}",
        f"coarse: {record['coarse_command_name']}",
        f"final: {record['behavior_9']}",
        f"path/speed/cause: {record['path_label']} / {record['speed_label']} / {record['cause_label']}",
        f"heading: {record['signed_heading_delta']:.1f} deg",
        f"lat/prog: {record['lateral_shift']:.2f} / {record['longitudinal_progress']:.2f} m",
        f"speed now/end: {record['speed_now']:.2f} / {record['future_end_speed']:.2f} m/s",
        f"lead/cross/merge/stopline: {int(record['same_lane_lead_found'])} / {int(record['crossing_conflict_flag'])} / {int(record['merge_conflict_flag'])} / {int(record['stopline_proximity_flag'])}",
        f"conf: {record['confidence_score']:.2f}",
    ]
    ax.text(
        0.02,
        0.98,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    panel = np.asarray(Image.open(buf).convert("RGB"))
    return cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)


def combine_panels(camera: np.ndarray, bev: np.ndarray) -> np.ndarray:
    target_height = camera.shape[0]
    scale = target_height / max(1, bev.shape[0])
    bev_resized = cv2.resize(
        bev,
        (int(bev.shape[1] * scale), target_height),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.hconcat([camera, bev_resized])
