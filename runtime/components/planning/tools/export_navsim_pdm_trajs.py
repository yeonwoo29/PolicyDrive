import argparse
import json
from pathlib import Path

import mmcv
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export Planning planning results as NAVSIM trajectory npy files."
    )
    parser.add_argument("--infos", required=True, help="Planning/NAVSIM info pkl")
    parser.add_argument("--results", required=True, help="Planning test output pkl")
    parser.add_argument("--output-dir", required=True, help="Directory for token.npy files")
    parser.add_argument("--manifest", required=True, help="Output manifest JSON")
    parser.add_argument("--num-poses", type=int, default=8, help="NAVSIM poses, default 4s/0.5s")
    parser.add_argument(
        "--lateral-sign",
        type=float,
        default=-1.0,
        help="Sign applied when mapping Planning lateral axis to NAVSIM y-left.",
    )
    return parser.parse_args()


def log_name_from_lidar_path(lidar_path):
    parts = Path(str(lidar_path).replace("\\", "/")).parts
    if "MergedPointCloud" in parts:
        idx = parts.index("MergedPointCloud")
        if idx > 0:
            return parts[idx - 1]
    return None


def to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def extend_xy(xy, num_poses):
    xy = np.asarray(xy, dtype=np.float32)
    if xy.shape[0] >= num_poses:
        return xy[:num_poses]
    if xy.shape[0] >= 2:
        step = xy[-1] - xy[-2]
    elif xy.shape[0] == 1:
        step = xy[0]
    else:
        xy = np.zeros((1, 2), dtype=np.float32)
        step = np.zeros((2,), dtype=np.float32)
    extra = [xy[-1] + step * (i + 1) for i in range(num_poses - xy.shape[0])]
    return np.concatenate([xy, np.asarray(extra, dtype=np.float32)], axis=0)


def headings_from_xy(xy):
    prev = np.concatenate([np.zeros((1, 2), dtype=np.float32), xy[:-1]], axis=0)
    delta = xy - prev
    headings = np.zeros((xy.shape[0],), dtype=np.float32)
    last_heading = 0.0
    for idx, step in enumerate(delta):
        if float(np.linalg.norm(step)) > 1e-3:
            last_heading = float(np.arctan2(step[1], step[0]))
        headings[idx] = last_heading
    return headings


def planning_plan_to_navsim_poses(plan, num_poses, lateral_sign):
    plan = to_numpy(plan).astype(np.float32)
    if plan.ndim != 2 or plan.shape[1] < 2:
        raise ValueError(f"Expected planning tensor with shape [T, 2+], got {plan.shape}")

    # Planning planning head uses [lateral, forward]. NAVSIM/nuPlan uses [x_forward, y_left].
    xy = np.stack([plan[:, 1], lateral_sign * plan[:, 0]], axis=-1).astype(np.float32)
    xy = extend_xy(xy, num_poses)
    headings = headings_from_xy(xy)
    return np.concatenate([xy, headings[:, None]], axis=-1).astype(np.float32)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    infos_payload = mmcv.load(args.infos)
    infos = infos_payload["infos"]
    results = mmcv.load(args.results)
    if len(infos) != len(results):
        raise ValueError(f"infos/results length mismatch: {len(infos)} vs {len(results)}")

    tokens = []
    log_names = []
    for info, result in zip(infos, results):
        token = info["token"]
        final_planning = result["img_bbox"]["final_planning"]
        poses = planning_plan_to_navsim_poses(final_planning, args.num_poses, args.lateral_sign)
        np.save(output_dir / f"{token}.npy", poses)
        tokens.append(token)
        log_name = log_name_from_lidar_path(info.get("lidar_path", ""))
        if log_name is not None:
            log_names.append(log_name)

    manifest = {
        "infos": args.infos,
        "results": args.results,
        "trajectory_dir": str(output_dir),
        "num_tokens": len(tokens),
        "tokens": tokens,
        "log_names": sorted(set(log_names)),
        "coordinate_mapping": {
            "navsim_x_forward": "planning_plan[:, 1]",
            "navsim_y_left": f"{args.lateral_sign} * planning_plan[:, 0]",
        },
        "num_poses": args.num_poses,
        "interval_length": 0.5,
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {len(tokens)} trajectories to {output_dir}")
    print(f"wrote manifest to {args.manifest}")
    print(f"log_names={len(set(log_names))}")


if __name__ == "__main__":
    main()
