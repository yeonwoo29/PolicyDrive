from argparse import ArgumentParser
import pickle

import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm

try:
    import mmcv
except ImportError:
    mmcv = None


NUM_COMMANDS = 3
PLAN_STEPS = 6
XY_DIMS = 2
COMMAND_NAMES = ["Turn Right", "Turn Left", "Go Straight"]


def parse_args():
    parser = ArgumentParser(
        description=(
            "Build command-aware planning anchors with KMeans and save them "
            "as a (3, K, 6, 2) numpy array."
        )
    )
    parser.add_argument(
        "--input",
        default="data/infos/nuscenes_infos_train.pkl",
        help="path to the training infos pickle",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=6,
        help="number of anchors to extract per command",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "output npy path; defaults to data/kmeans/"
            "kmeans_plan_by_cmd_<clusters>.npy"
        ),
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=0,
        help="random state for sklearn KMeans",
    )
    return parser.parse_args()


def _normalize_plan_traj(plan_traj):
    traj = np.asarray(plan_traj, dtype=np.float32).cumsum(axis=-2)
    traj = traj.reshape(-1, PLAN_STEPS, XY_DIMS)
    if traj.shape[0] != 1:
        raise ValueError(
            f"Expected a single ego future trajectory, but got shape {traj.shape}."
        )
    return traj[0]


def _normalize_plan_mask(plan_mask):
    mask = np.asarray(plan_mask).reshape(-1)
    return mask


def _extract_cmd(cmd_onehot):
    cmd = np.asarray(cmd_onehot, dtype=np.int32)
    cmd = np.argmax(cmd, axis=-1)
    cmd = int(np.reshape(cmd, -1)[0])
    if cmd < 0 or cmd >= NUM_COMMANDS:
        raise ValueError(f"Command index {cmd} is out of range [0, {NUM_COMMANDS}).")
    return cmd


def _load_infos(input_path):
    if mmcv is not None:
        return mmcv.load(input_path)

    with open(input_path, "rb") as f:
        return pickle.load(f)


def main():
    args = parse_args()
    output_path = (
        args.output
        if args.output is not None
        else f"data/kmeans/kmeans_plan_by_cmd_{args.clusters}.npy"
    )

    data = _load_infos(args.input)
    data_infos = list(sorted(data["infos"], key=lambda e: e["timestamp"]))
    navi_trajs = [[] for _ in range(NUM_COMMANDS)]

    for info in tqdm(data_infos, desc="Collecting trajectories"):
        plan_traj = _normalize_plan_traj(info["gt_ego_fut_trajs"])
        plan_mask = _normalize_plan_mask(info["gt_ego_fut_masks"])
        cmd = _extract_cmd(info["gt_ego_fut_cmd"])

        if plan_mask.sum() != PLAN_STEPS:
            continue

        navi_trajs[cmd].append(plan_traj)

    print("Collected valid trajectories per command:")
    for cmd, trajs in enumerate(navi_trajs):
        num_trajs = len(trajs)
        num_points = num_trajs * PLAN_STEPS
        print(
            f"  Command {cmd} ({COMMAND_NAMES[cmd]}): "
            f"{num_trajs} trajectories, {num_points} trajectory points"
        )

    clusters = []
    for cmd, trajs in enumerate(navi_trajs):
        if len(trajs) < args.clusters:
            raise ValueError(
                f"Command {cmd} only has {len(trajs)} valid trajectories, "
                f"but {args.clusters} clusters were requested."
            )

        cmd_trajs = np.stack(trajs, axis=0).reshape(-1, PLAN_STEPS * XY_DIMS)
        kmeans = KMeans(n_clusters=args.clusters, random_state=args.random_state)
        cluster = kmeans.fit(cmd_trajs).cluster_centers_
        cluster = cluster.reshape(args.clusters, PLAN_STEPS, XY_DIMS).astype(
            np.float32
        )
        clusters.append(cluster)
        print(
            f"Command {cmd} ({COMMAND_NAMES[cmd]}): {len(trajs)} valid trajectories -> "
            f"{cluster.shape[0]} anchors"
        )

    clusters = np.stack(clusters, axis=0)
    print(f"Saving anchors with shape {clusters.shape} to {output_path}")
    np.save(output_path, clusters)


if __name__ == "__main__":
    main()
