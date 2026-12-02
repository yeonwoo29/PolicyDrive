import argparse
import pickle
from pathlib import Path

import mmcv
import numpy as np
from pyquaternion import Quaternion


CAMERA_MAP = {
    'CAM_FRONT_LEFT': 'CAM_L0',
    'CAM_FRONT': 'CAM_F0',
    'CAM_FRONT_RIGHT': 'CAM_R0',
    'CAM_BACK_LEFT': 'CAM_L2',
    'CAM_BACK': 'CAM_B0',
    'CAM_BACK_RIGHT': 'CAM_R2',
}

CLASS_MAP = {
    'vehicle': 'car',
    'car': 'car',
    'truck': 'truck',
    'bus': 'bus',
    'bicycle': 'bicycle',
    'motorcycle': 'motorcycle',
    'pedestrian': 'pedestrian',
    'barrier': 'barrier',
    'traffic_cone': 'traffic_cone',
    'trafficcone': 'traffic_cone',
}

CLASS_NAMES = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]


def _as_quat(rotation):
    rotation = np.asarray(rotation)
    if rotation.shape == (4,):
        return rotation.astype(np.float64).tolist()
    if rotation.shape == (3, 3):
        return Quaternion(matrix=rotation).elements.tolist()
    raise ValueError(f'Unsupported rotation shape: {rotation.shape}')


def _make_transform(rotation, translation):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Quaternion(_as_quat(rotation)).rotation_matrix
    transform[:3, 3] = np.asarray(translation, dtype=np.float64)
    return transform


def _convert_camera(frame, navsim_cam, perception_cam, sensor_root):
    cam = frame['cams'][navsim_cam]
    data_path = str(sensor_root / cam['data_path'])
    sensor2lidar = _make_transform(
        cam['sensor2lidar_rotation'], cam['sensor2lidar_translation'])
    lidar2ego = _make_transform(
        frame['lidar2ego_rotation'], frame['lidar2ego_translation'])
    sensor2ego = lidar2ego @ sensor2lidar
    sensor2ego_rotation = Quaternion(matrix=sensor2ego[:3, :3]).elements.tolist()
    sensor2ego_translation = sensor2ego[:3, 3].astype(np.float64)

    return {
        'data_path': data_path,
        'type': perception_cam,
        'sample_data_token': f'{frame["token"]}_{perception_cam}',
        'sensor2ego_translation': sensor2ego_translation,
        'sensor2ego_rotation': sensor2ego_rotation,
        'ego2global_translation': np.asarray(
            frame['ego2global_translation'], dtype=np.float64),
        'ego2global_rotation': _as_quat(frame['ego2global_rotation']),
        'timestamp': frame['timestamp'],
        'sensor2lidar_rotation': np.asarray(
            cam['sensor2lidar_rotation'], dtype=np.float64),
        'sensor2lidar_translation': np.asarray(
            cam['sensor2lidar_translation'], dtype=np.float64),
        'cam_intrinsic': np.asarray(cam['cam_intrinsic'], dtype=np.float64),
    }


def _convert_annotations(frame):
    anns = frame['anns']
    boxes = np.asarray(anns['gt_boxes'], dtype=np.float32)
    names_raw = np.asarray(anns['gt_names'])
    velocity = np.asarray(anns['gt_velocity_3d'], dtype=np.float32)

    keep_indices = []
    mapped_names = []
    for index, name in enumerate(names_raw):
        mapped = CLASS_MAP.get(str(name))
        if mapped in CLASS_NAMES:
            keep_indices.append(index)
            mapped_names.append(mapped)

    if keep_indices:
        keep_indices = np.asarray(keep_indices, dtype=np.int64)
        boxes = boxes[keep_indices]
        velocity = velocity[keep_indices][:, :2]
        names = np.asarray(mapped_names)
    else:
        boxes = np.zeros((0, 7), dtype=np.float32)
        velocity = np.zeros((0, 2), dtype=np.float32)
        names = np.asarray([], dtype='<U1')

    labels = np.asarray([CLASS_NAMES.index(name) for name in names], dtype=np.int64)
    valid_flag = np.ones((boxes.shape[0],), dtype=np.bool_)
    num_lidar_pts = np.ones((boxes.shape[0],), dtype=np.int32)
    num_radar_pts = np.zeros((boxes.shape[0],), dtype=np.int32)
    return boxes, names, velocity, labels, valid_flag, num_lidar_pts, num_radar_pts


def _has_required_images(frame, sensor_root):
    for navsim_cam in CAMERA_MAP.values():
        if navsim_cam not in frame.get('cams', {}):
            return False
        if not (sensor_root / frame['cams'][navsim_cam]['data_path']).exists():
            return False
    return True


def _convert_frame(frame, sensor_root):
    boxes, names, velocity, labels, valid_flag, num_lidar_pts, num_radar_pts = (
        _convert_annotations(frame))
    ann_boxes = np.concatenate([boxes, velocity], axis=1).astype(np.float32)
    cams = {
        perception_cam: _convert_camera(frame, navsim_cam, perception_cam, sensor_root)
        for perception_cam, navsim_cam in CAMERA_MAP.items()
    }
    lidar_path = str(sensor_root / frame['lidar_path'])
    return {
        'lidar_path': lidar_path,
        'token': frame['token'],
        'sweeps': [],
        'cams': cams,
        'lidar2ego_translation': np.asarray(
            frame['lidar2ego_translation'], dtype=np.float64),
        'lidar2ego_rotation': _as_quat(frame['lidar2ego_rotation']),
        'ego2global_translation': np.asarray(
            frame['ego2global_translation'], dtype=np.float64),
        'ego2global_rotation': _as_quat(frame['ego2global_rotation']),
        'timestamp': int(frame['timestamp']),
        'gt_boxes': boxes,
        'gt_names': names,
        'gt_velocity': velocity,
        'num_lidar_pts': num_lidar_pts,
        'num_radar_pts': num_radar_pts,
        'valid_flag': valid_flag,
        'ann_infos': (list(ann_boxes), labels.tolist()),
        'scene_token': frame.get('scene_token', frame.get('log_token', '')),
        'lidar_token': f'{frame["token"]}_lidar',
    }


def _iter_log_frames(navsim_log_root, max_log_files, frame_stride,
                     max_frames_per_log, valid_log_stems=None):
    log_files = sorted(Path(navsim_log_root).glob('*.pkl'))
    if valid_log_stems is not None:
        log_files = [
            log_file for log_file in log_files if log_file.stem in valid_log_stems
        ]
    if max_log_files:
        log_files = log_files[:max_log_files]
    for log_file in log_files:
        try:
            with open(log_file, 'rb') as file:
                frames = pickle.load(file)
        except Exception as exc:
            print(f'Skip {log_file}: {exc}')
            continue
        if not isinstance(frames, list):
            continue
        for frame_index, frame in enumerate(frames):
            if frame_index % frame_stride != 0:
                continue
            if isinstance(frame, dict):
                yield frame


def build_infos(args):
    sensor_root = Path(args.sensor_root)
    valid_log_stems = {
        path.name
        for path in sensor_root.iterdir()
        if path.is_dir()
    } if sensor_root.exists() else None
    infos = []
    log_counts = {}
    target_count = args.train_count + args.val_count
    for frame in _iter_log_frames(args.navsim_log_root, args.max_log_files,
                                  args.frame_stride,
                                  args.max_frames_per_log,
                                  valid_log_stems):
        if not _has_required_images(frame, sensor_root):
            continue
        log_key = str(frame.get('lidar_path', '')).split('/')[0]
        if args.max_frames_per_log and log_counts.get(
                log_key, 0) >= args.max_frames_per_log:
            continue
        info = _convert_frame(frame, sensor_root)
        if args.require_boxes and len(info['gt_boxes']) == 0:
            continue
        infos.append(info)
        log_counts[log_key] = log_counts.get(log_key, 0) + 1
        if len(infos) >= target_count:
            break

    if len(infos) < target_count:
        raise RuntimeError(
            f'Only found {len(infos)} usable frames, needed {target_count}.')

    return infos[:args.train_count], infos[args.train_count:target_count]


def dump_split(path, infos):
    mmcv.dump(
        {'infos': infos, 'metadata': {'version': 'navsim-trainval-perception'}},
        str(path))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--navsim-log-root',
        default='/data/navsim/dataset/navsim_logs/trainval/trainval')
    parser.add_argument(
        '--sensor-root',
        default='/data/navsim/dataset/sensor_blobs/trainval')
    parser.add_argument(
        '--output-root',
        default='data/navsim_perception')
    parser.add_argument('--train-count', type=int, default=16)
    parser.add_argument('--val-count', type=int, default=4)
    parser.add_argument('--max-log-files', type=int, default=0)
    parser.add_argument('--frame-stride', type=int, default=1)
    parser.add_argument('--max-frames-per-log', type=int, default=0)
    parser.add_argument('--require-boxes', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    train_infos, val_infos = build_infos(args)
    train_path = output_root / 'navsim_perception_infos_train.pkl'
    val_path = output_root / 'navsim_perception_infos_val.pkl'
    dump_split(train_path, train_infos)
    dump_split(val_path, val_infos)
    print(f'wrote {train_path} ({len(train_infos)} infos)')
    print(f'wrote {val_path} ({len(val_infos)} infos)')


if __name__ == '__main__':
    main()
