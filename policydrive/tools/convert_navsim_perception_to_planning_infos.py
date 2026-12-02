import argparse
import copy
import math
from collections import defaultdict

import mmcv
import numpy as np
from pyquaternion import Quaternion


EMPTY_MAP_ANNOS = {
    "ped_crossing": [],
    "divider": [],
    "boundary": [],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add Planning planning-eval fields to NAVSIM Perception infos."
    )
    parser.add_argument("--input", required=True, help="NAVSIM Perception info pkl")
    parser.add_argument("--output", required=True, help="Output Planning info pkl")
    parser.add_argument("--future-steps", type=int, default=6)
    return parser.parse_args()


def lidar_to_global(info):
    lidar2ego = np.eye(4, dtype=np.float64)
    lidar2ego[:3, :3] = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
    lidar2ego[:3, 3] = np.asarray(info["lidar2ego_translation"], dtype=np.float64)

    ego2global = np.eye(4, dtype=np.float64)
    ego2global[:3, :3] = Quaternion(info["ego2global_rotation"]).rotation_matrix
    ego2global[:3, 3] = np.asarray(info["ego2global_translation"], dtype=np.float64)
    return ego2global @ lidar2ego


def local_xy(cur_info, fut_info):
    cur_inv = np.linalg.inv(lidar_to_global(cur_info))
    fut_pose = lidar_to_global(fut_info)
    fut_origin = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    local = cur_inv @ (fut_pose @ fut_origin)
    return local[:2].astype(np.float32)


def local_yaw(info):
    pose = lidar_to_global(info)
    return math.atan2(pose[1, 0], pose[0, 0])


def make_ego_future(infos, scene_indices, scene_positions, index, future_steps):
    cur_info = infos[index]
    scene = cur_info["scene_token"]
    scene_order = scene_indices[scene]
    scene_pos = scene_positions[index]
    pos = []
    mask = np.zeros((future_steps,), dtype=np.float32)
    for step in range(1, future_steps + 1):
        fut_pos = scene_pos + step
        if fut_pos >= len(scene_order):
            pos.append(pos[-1].copy() if pos else np.zeros((2,), dtype=np.float32))
            continue
        fut_idx = scene_order[fut_pos]
        pos.append(local_xy(cur_info, infos[fut_idx]))
        mask[step - 1] = 1.0
    pos = np.stack(pos, axis=0).astype(np.float32)
    prev = np.concatenate([np.zeros((1, 2), dtype=np.float32), pos[:-1]], axis=0)
    deltas = (pos - prev).astype(np.float32)
    return deltas, mask, pos


def make_command(cumulative_xy):
    final = cumulative_xy[-1]
    if final[1] > 2.0:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if final[1] < -2.0:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def make_ego_status(infos, scene_indices, scene_positions, index):
    info = infos[index]
    scene_order = scene_indices[info["scene_token"]]
    scene_pos = scene_positions[index]
    ts = float(info["timestamp"]) / 1e6
    status = np.zeros((10,), dtype=np.float32)

    if scene_pos > 0:
        prev = infos[scene_order[scene_pos - 1]]
        dt = max(ts - float(prev["timestamp"]) / 1e6, 1e-3)
        velocity_xy = local_xy(prev, info) / dt
        # Express previous-to-current velocity in the current lidar frame.
        yaw_delta = local_yaw(prev) - local_yaw(info)
        rot = np.array(
            [
                [math.cos(yaw_delta), -math.sin(yaw_delta)],
                [math.sin(yaw_delta), math.cos(yaw_delta)],
            ],
            dtype=np.float32,
        )
        velocity_xy = (rot @ velocity_xy).astype(np.float32)
    elif scene_pos + 1 < len(scene_order):
        nxt = infos[scene_order[scene_pos + 1]]
        dt = max(float(nxt["timestamp"]) / 1e6 - ts, 1e-3)
        velocity_xy = local_xy(info, nxt) / dt
    else:
        velocity_xy = np.zeros((2,), dtype=np.float32)

    status[0:2] = velocity_xy
    status[2] = float(np.linalg.norm(velocity_xy))

    if scene_pos > 0 and scene_pos + 1 < len(scene_order):
        prev = infos[scene_order[scene_pos - 1]]
        nxt = infos[scene_order[scene_pos + 1]]
        dt = max(float(nxt["timestamp"] - prev["timestamp"]) / 1e6, 1e-3)
        yaw_rate = (local_yaw(nxt) - local_yaw(prev)) / dt
        status[5] = np.float32(yaw_rate)
    status[6] = status[1]
    return status


def ensure_array(info):
    info["gt_boxes"] = np.asarray(info.get("gt_boxes", []), dtype=np.float32).reshape(-1, 7)
    info["gt_velocity"] = np.asarray(info.get("gt_velocity", []), dtype=np.float32).reshape(-1, 2)
    info["gt_names"] = np.asarray(info.get("gt_names", []))
    info["valid_flag"] = np.asarray(
        info.get("valid_flag", np.ones((len(info["gt_boxes"]),), dtype=bool))
    ).astype(bool)
    info["num_lidar_pts"] = np.asarray(
        info.get("num_lidar_pts", np.ones((len(info["gt_boxes"]),), dtype=np.int64))
    )
    info["num_radar_pts"] = np.asarray(
        info.get("num_radar_pts", np.zeros((len(info["gt_boxes"]),), dtype=np.int64))
    )


def main():
    args = parse_args()
    data = mmcv.load(args.input)
    infos = sorted(data["infos"], key=lambda x: x["timestamp"])
    scene_indices = defaultdict(list)
    for idx, info in enumerate(infos):
        scene_indices[info["scene_token"]].append(idx)
    scene_positions = {
        idx: pos
        for indices in scene_indices.values()
        for pos, idx in enumerate(indices)
    }

    converted = []
    kept_full_future = 0
    for idx, src in enumerate(infos):
        info = copy.deepcopy(src)
        ensure_array(info)
        traj, mask, cumulative = make_ego_future(
            infos, scene_indices, scene_positions, idx, args.future_steps)
        if mask.all():
            kept_full_future += 1

        num_boxes = len(info["gt_boxes"])
        info["map_location"] = info.get("map_location", "navsim")
        info["map_annos"] = copy.deepcopy(EMPTY_MAP_ANNOS)
        info["ego_status"] = make_ego_status(infos, scene_indices, scene_positions, idx)
        info["gt_agent_fut_trajs"] = np.zeros((num_boxes, args.future_steps, 2), dtype=np.float32)
        info["gt_agent_fut_masks"] = np.zeros((num_boxes, args.future_steps), dtype=np.float32)
        info["gt_ego_fut_trajs"] = traj
        info["gt_ego_fut_masks"] = mask
        info["gt_ego_fut_cmd"] = make_command(cumulative)
        info["gt_ego_behavior"] = np.array(-1, dtype=np.int64)
        info["gt_ego_behavior_valid"] = np.array(0.0, dtype=np.float32)
        info["gt_ego_behavior_confidence"] = np.array(0.0, dtype=np.float32)
        info["gt_ego_behavior_speed"] = np.array(-1, dtype=np.int64)
        info["gt_ego_behavior_speed_valid"] = np.array(0.0, dtype=np.float32)
        info["gt_ego_behavior_cause"] = np.array(-1, dtype=np.int64)
        info["gt_ego_behavior_cause_valid"] = np.array(0.0, dtype=np.float32)
        converted.append(info)

    out = {
        "infos": converted,
        "metadata": {"version": "navsim-trainval-perception"},
    }
    mmcv.dump(out, args.output)
    print(f"wrote {args.output}")
    print(f"infos={len(converted)} full_future={kept_full_future}")


if __name__ == "__main__":
    main()
