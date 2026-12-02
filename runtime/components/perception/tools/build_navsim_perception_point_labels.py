import argparse
from pathlib import Path

import mmcv
import numpy as np


CLASS_NAMES = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]


def read_pcd_xyz(path):
    with open(path, 'rb') as file:
        header = []
        while True:
            line = file.readline()
            if not line:
                raise EOFError(path)
            header.append(line.decode('ascii', errors='ignore').strip())
            if line.startswith(b'DATA'):
                break

        meta = {}
        for line in header:
            parts = line.split()
            if parts:
                meta[parts[0]] = parts[1:]

        if meta.get('DATA', [''])[0] != 'binary':
            raise ValueError(f'Only binary PCD is supported: {path}')

        fields = meta['FIELDS']
        sizes = list(map(int, meta['SIZE']))
        types = meta['TYPE']
        points = int(meta['POINTS'][0])
        dtype_fields = []
        for name, size, type_code in zip(fields, sizes, types):
            if type_code == 'F' and size == 4:
                dtype = '<f4'
            elif type_code == 'F' and size == 8:
                dtype = '<f8'
            elif type_code == 'U' and size == 1:
                dtype = 'u1'
            elif type_code == 'U' and size == 2:
                dtype = '<u2'
            elif type_code == 'U' and size == 4:
                dtype = '<u4'
            elif type_code == 'I' and size == 1:
                dtype = 'i1'
            elif type_code == 'I' and size == 2:
                dtype = '<i2'
            elif type_code == 'I' and size == 4:
                dtype = '<i4'
            else:
                raise ValueError(
                    f'Unsupported PCD field: {(name, size, type_code)}')
            dtype_fields.append((name, dtype))

        data = np.frombuffer(
            file.read(), dtype=np.dtype(dtype_fields), count=points)

    xyz = np.stack([data['x'], data['y'], data['z']], axis=1).astype(np.float32)
    return xyz[np.isfinite(xyz).all(axis=1)]


def points_in_boxes_labels(points, boxes, names):
    labels = np.full((points.shape[0],), -1, dtype=np.float32)
    if len(boxes) == 0:
        return labels

    for box, name in zip(boxes, names):
        if name not in CLASS_NAMES:
            continue
        center = box[:3].astype(np.float32)
        length, width, height = box[3:6].astype(np.float32)
        yaw = float(box[6])
        delta = points - center
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        local_x = delta[:, 0] * cos_yaw + delta[:, 1] * sin_yaw
        local_y = -delta[:, 0] * sin_yaw + delta[:, 1] * cos_yaw
        local_z = delta[:, 2]
        inside = (
            (np.abs(local_x) <= length * 0.5)
            & (np.abs(local_y) <= width * 0.5)
            & (np.abs(local_z) <= height * 0.5)
        )
        labels[inside] = CLASS_NAMES.index(name)
    return labels


def project_points(points, labels, cam_info, image_width, image_height,
                   min_depth, max_depth):
    rotation = np.asarray(cam_info['sensor2lidar_rotation'], dtype=np.float64)
    translation = np.asarray(
        cam_info['sensor2lidar_translation'], dtype=np.float64)
    intrinsic = np.asarray(cam_info['cam_intrinsic'], dtype=np.float64)

    points_cam = (points.astype(np.float64) - translation) @ rotation
    depth = points_cam[:, 2]
    uv = points_cam[:, :2] / np.maximum(depth[:, None], 1e-6)
    uv = uv @ intrinsic[:2, :2].T + intrinsic[:2, 2]

    valid = (
        (depth >= min_depth)
        & (depth <= max_depth)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < image_width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < image_height)
    )
    projected = np.stack(
        [uv[valid, 0], uv[valid, 1], depth[valid], labels[valid]], axis=0)
    if projected.shape[1] > 0:
        order = np.argsort(projected[2])[::-1]
        projected = projected[:, order]
    return projected.astype(np.float32)


def process_info_pkl(info_pkl, output_root, args):
    data = mmcv.load(str(info_pkl), file_format='pkl')
    infos = data['infos']
    progress = mmcv.ProgressBar(len(infos))

    for info in infos:
        token = info['token']
        frame_dir = output_root / token
        frame_dir.mkdir(parents=True, exist_ok=True)
        target_paths = {
            cam_name: frame_dir / f'{cam_name}.npy'
            for cam_name in info['cams']
        }
        for cam_name, path in target_paths.items():
            info['cams'][cam_name]['point_label_path'] = str(path)

        if not args.overwrite and all(path.exists()
                                      for path in target_paths.values()):
            progress.update()
            continue

        points = read_pcd_xyz(info['lidar_path'])
        labels = points_in_boxes_labels(points, info['gt_boxes'],
                                        info['gt_names'])
        for cam_name, cam_info in info['cams'].items():
            projected = project_points(
                points, labels, cam_info, args.image_width,
                args.image_height, args.min_depth, args.max_depth)
            np.save(target_paths[cam_name], projected)
        progress.update()

    mmcv.dump(data, str(info_pkl))
    print(f'updated {info_pkl}')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--info-pkl', nargs='+', required=True)
    parser.add_argument(
        '--output-root',
        default='data/navsim_perception/point_labels')
    parser.add_argument('--image-width', type=int, default=1920)
    parser.add_argument('--image-height', type=int, default=1080)
    parser.add_argument('--min-depth', type=float, default=1.0)
    parser.add_argument('--max-depth', type=float, default=60.0)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for info_pkl in args.info_pkl:
        process_info_pkl(Path(info_pkl), output_root, args)


if __name__ == '__main__':
    main()
