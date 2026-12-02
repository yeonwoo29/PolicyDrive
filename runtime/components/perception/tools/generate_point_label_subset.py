#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os.path as osp
import pickle
from pathlib import Path
from typing import List

import numpy as np
from nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points
from pyquaternion import Quaternion

CAMERA_NAMES = (
    'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ann-pkl', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('/data/nuscene'))
    parser.add_argument('--save-dir-name', type=str, default='samples_point_label')
    parser.add_argument('--load-interval', type=int, default=1)
    parser.add_argument('--limit-samples', type=int, default=None)
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--progress-every', type=int, default=20)
    return parser.parse_args()


def load_infos(path: Path, load_interval: int) -> List[dict]:
    with path.open('rb') as handle:
        payload = pickle.load(handle)
    infos = payload['infos'] if isinstance(payload, dict) and 'infos' in payload else payload
    infos = list(sorted(infos, key=lambda item: item['timestamp']))
    if load_interval > 1:
        infos = infos[::load_interval]
    return infos


def output_path(data_root: Path, camera_filename: str, save_dir_name: str) -> Path:
    relative = camera_filename.replace('samples', save_dir_name).replace('.jpg', '.npy')
    return data_root / relative


def build_point_labels_for_sample(nusc: NuScenes, sample_token: str, data_root: Path, save_dir_name: str, skip_existing: bool) -> int:
    sample = nusc.get('sample', sample_token)
    sample_data = sample['data']
    pointsensor_token = sample_data['LIDAR_TOP']
    pointsensor = nusc.get('sample_data', pointsensor_token)
    pcl_path = osp.join(nusc.dataroot, pointsensor['filename'])
    pc = LidarPointCloud.from_file(pcl_path)

    cs_record = nusc.get('calibrated_sensor', pointsensor['calibrated_sensor_token'])
    pc.rotate(Quaternion(cs_record['rotation']).rotation_matrix)
    pc.translate(np.array(cs_record['translation']))

    poserecord = nusc.get('ego_pose', pointsensor['ego_pose_token'])
    pc.rotate(Quaternion(poserecord['rotation']).rotation_matrix)
    pc.translate(np.array(poserecord['translation']))

    written = 0
    for camera_name in CAMERA_NAMES:
        camera_token = sample_data[camera_name]
        cam = nusc.get('sample_data', camera_token)
        label_save_path = output_path(data_root, cam['filename'], save_dir_name)
        if skip_existing and label_save_path.exists():
            continue

        pc_tmp = LidarPointCloud(pc.points.copy())
        poserecord = nusc.get('ego_pose', cam['ego_pose_token'])
        pc_tmp.translate(-np.array(poserecord['translation']))
        pc_tmp.rotate(Quaternion(poserecord['rotation']).rotation_matrix.T)

        cs_record = nusc.get('calibrated_sensor', cam['calibrated_sensor_token'])
        pc_tmp.translate(-np.array(cs_record['translation']))
        pc_tmp.rotate(Quaternion(cs_record['rotation']).rotation_matrix.T)

        points_depth = pc_tmp.points[2, :]
        points = view_points(pc_tmp.points[:3, :], np.array(cs_record['camera_intrinsic']), normalize=True)
        mask = np.ones(points_depth.shape[0], dtype=bool)
        mask = np.logical_and(mask, points_depth > 1.0)
        mask = np.logical_and(mask, points[0, :] > 1)
        mask = np.logical_and(mask, points[0, :] < 1600 - 1)
        mask = np.logical_and(mask, points[1, :] > 1)
        mask = np.logical_and(mask, points[1, :] < 900 - 1)
        points = points[:, mask]
        points_depth = points_depth[mask]
        pseudo_semantic = np.ones(points_depth.shape, dtype=np.float32)
        points_label = np.concatenate(
            [points[:2], points_depth[np.newaxis, :], pseudo_semantic[np.newaxis, :]],
            axis=0,
        )

        label_save_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(label_save_path, points_label)
        written += 1
    return written


def main() -> None:
    args = parse_args()
    infos = load_infos(args.ann_pkl, args.load_interval)
    if args.limit_samples is not None:
        infos = infos[: int(args.limit_samples)]
    sample_tokens = [info['token'] for info in infos]
    print(f'[point-label] selected_samples={len(sample_tokens)}', flush=True)

    nusc = NuScenes(version='v1.0-trainval', dataroot=str(args.data_root), verbose=False)
    written = 0
    for index, sample_token in enumerate(sample_tokens, start=1):
        written += build_point_labels_for_sample(
            nusc,
            sample_token=sample_token,
            data_root=args.data_root,
            save_dir_name=args.save_dir_name,
            skip_existing=args.skip_existing,
        )
        if args.progress_every > 0 and (index % args.progress_every == 0 or index == len(sample_tokens)):
            print(f'[point-label] done={index}/{len(sample_tokens)} camera_files_written={written}', flush=True)


if __name__ == '__main__':
    main()
