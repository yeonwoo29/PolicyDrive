import argparse
import gc
import json
import os
import shutil

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from tools.analysis_tools.visualize_perception_intermediates import (
    build_model_and_dataset,
    enable_safe_inverse_fallback,
    ensure_dir,
    prepare_data,
)


GT_OUTLINE = (46, 160, 67, 255)
GT_FILL = (46, 160, 67, 40)
PRED_OUTLINE = (220, 20, 60, 255)
PRED_FILL = (220, 20, 60, 40)
GRID_COLOR = (210, 214, 220, 255)
AXIS_COLOR = (120, 128, 140, 255)
TEXT_COLOR = (20, 24, 28, 255)
BG_COLOR = (248, 249, 251, 255)
PANEL_COLOR = (255, 255, 255, 235)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Render GT and predicted BEV box overlays for Perception.')
    parser.add_argument('config', help='config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--sample-idx',
        type=int,
        default=0,
        help='starting validation sample index to render')
    parser.add_argument(
        '--num-samples',
        type=int,
        default=100,
        help='number of consecutive validation samples to render')
    parser.add_argument(
        '--out-dir',
        default='work_dirs/perception-r50-nuimage-cbgs/bev_box_overlays',
        help='directory to save overlay images')
    parser.add_argument(
        '--device',
        default='cuda:0',
        help='device used for inference')
    parser.add_argument(
        '--score-thr',
        type=float,
        default=0.30,
        help='prediction score threshold used for drawing')
    parser.add_argument(
        '--canvas-size',
        type=int,
        default=1280,
        help='output image size in pixels')
    parser.add_argument(
        '--grid-step',
        type=float,
        default=10.0,
        help='grid spacing in meters')
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='re-generate outputs even if they already exist')
    parser.add_argument(
        '--copy-source-images',
        action='store_true',
        help='copy the original six camera images into the same output folder')
    return parser.parse_args()


def box_to_cpu(boxes):
    return type(boxes)(
        boxes.tensor.detach().float().cpu(),
        box_dim=boxes.box_dim,
        with_yaw=boxes.with_yaw)


def tensor_to_cpu(tensor):
    if tensor is None:
        return None
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu()
    return torch.as_tensor(tensor)


def extract_pipeline_gt(dataset, sample_idx):
    raw_item = dataset[sample_idx]
    gt_container = raw_item['gt_bboxes_3d'][0]
    gt_boxes = box_to_cpu(gt_container.data)
    ann_labels = dataset.data_infos[sample_idx]['ann_infos'][1]
    gt_labels = torch.as_tensor(ann_labels, dtype=torch.int64)
    return gt_boxes, gt_labels


def filter_boxes(boxes, bev_range, scores=None, score_thr=0.0):
    if len(boxes) == 0:
        if scores is None:
            return boxes, None, boxes.tensor.new_zeros((0,), dtype=torch.bool)
        return boxes, scores[:0], boxes.tensor.new_zeros((0,), dtype=torch.bool)

    mask = boxes.in_range_bev(bev_range)
    if scores is not None:
        mask = mask & (scores >= score_thr)
    filtered_boxes = boxes[mask]
    filtered_scores = None if scores is None else scores[mask]
    return filtered_boxes, filtered_scores, mask


def copy_source_images(data_info, cam_names, sample_idx, out_dir):
    copied_paths = []
    for cam_name in cam_names:
        source_path = data_info['cams'][cam_name]['data_path']
        extension = os.path.splitext(source_path)[1] or '.jpg'
        target_path = os.path.join(
            out_dir, f'sample_{sample_idx:06d}_{cam_name}{extension.lower()}')
        shutil.copy2(source_path, target_path)
        copied_paths.append(target_path)
    return copied_paths


def get_bottom_polygons(boxes):
    if len(boxes) == 0:
        return np.zeros((0, 4, 2), dtype=np.float32)
    corners = boxes.corners[:, [0, 3, 7, 4], :2]
    return corners.detach().cpu().numpy()


def get_heading_segments(boxes):
    if len(boxes) == 0:
        return np.zeros((0, 2, 2), dtype=np.float32)
    bottom = boxes.corners[:, [0, 3, 7, 4], :2].detach().cpu().numpy()
    centers = boxes.bottom_center[:, :2].detach().cpu().numpy()
    front = bottom[:, 2:4].mean(axis=1)
    return np.stack([centers, front], axis=1)


def world_to_canvas(points, bev_range, canvas_size):
    points = np.asarray(points, dtype=np.float32)
    x_min, y_min, x_max, y_max = bev_range
    canvas_w = canvas_size
    canvas_h = canvas_size
    x = points[..., 0]
    y = points[..., 1]
    u = (y_max - y) / (y_max - y_min) * (canvas_w - 1)
    v = (x_max - x) / (x_max - x_min) * (canvas_h - 1)
    return np.stack([u, v], axis=-1)


def draw_grid(draw, bev_range, canvas_size, grid_step):
    x_min, y_min, x_max, y_max = bev_range
    start_x = np.ceil(x_min / grid_step) * grid_step
    start_y = np.ceil(y_min / grid_step) * grid_step

    for x in np.arange(start_x, x_max + 1e-3, grid_step):
        line = world_to_canvas(
            np.array([[x, y_min], [x, y_max]], dtype=np.float32),
            bev_range,
            canvas_size)
        draw.line([tuple(line[0]), tuple(line[1])], fill=GRID_COLOR, width=1)

    for y in np.arange(start_y, y_max + 1e-3, grid_step):
        line = world_to_canvas(
            np.array([[x_min, y], [x_max, y]], dtype=np.float32),
            bev_range,
            canvas_size)
        draw.line([tuple(line[0]), tuple(line[1])], fill=GRID_COLOR, width=1)

    x_axis = world_to_canvas(
        np.array([[0.0, y_min], [0.0, y_max]], dtype=np.float32),
        bev_range,
        canvas_size)
    y_axis = world_to_canvas(
        np.array([[x_min, 0.0], [x_max, 0.0]], dtype=np.float32),
        bev_range,
        canvas_size)
    draw.line([tuple(x_axis[0]), tuple(x_axis[1])], fill=AXIS_COLOR, width=2)
    draw.line([tuple(y_axis[0]), tuple(y_axis[1])], fill=AXIS_COLOR, width=2)


def draw_ego_marker(draw, bev_range, canvas_size):
    center = world_to_canvas(np.array([[0.0, 0.0]], dtype=np.float32), bev_range,
                             canvas_size)[0]
    triangle = np.array([
        [1.8, 0.0],
        [-1.2, 0.9],
        [-1.2, -0.9],
    ], dtype=np.float32)
    triangle = world_to_canvas(triangle, bev_range, canvas_size)
    draw.polygon([tuple(point) for point in triangle], fill=(33, 37, 41, 220))
    draw.ellipse(
        (center[0] - 4, center[1] - 4, center[0] + 4, center[1] + 4),
        fill=(255, 255, 255, 255),
        outline=(33, 37, 41, 255))


def draw_boxes(canvas, boxes, bev_range, canvas_size, outline, fill):
    polygons = world_to_canvas(get_bottom_polygons(boxes), bev_range, canvas_size)
    headings = world_to_canvas(get_heading_segments(boxes), bev_range, canvas_size)

    overlay = Image.new('RGBA', canvas.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay, 'RGBA')
    for polygon in polygons:
        points = [tuple(point) for point in polygon]
        overlay_draw.polygon(points, fill=fill)
        overlay_draw.line(points + [points[0]], fill=outline, width=3)
    for heading in headings:
        overlay_draw.line(
            [tuple(heading[0]), tuple(heading[1])],
            fill=outline,
            width=3)
    return Image.alpha_composite(canvas, overlay)


def add_legend(canvas, sample_idx, gt_count, pred_count, score_thr):
    draw = ImageDraw.Draw(canvas, 'RGBA')
    font = ImageFont.load_default()
    lines = [
        f'sample {sample_idx:06d}',
        f'GT boxes: {gt_count}',
        f'Pred boxes: {pred_count} @ score >= {score_thr:.2f}',
    ]
    panel_xy = (24, 24, 360, 124)
    draw.rounded_rectangle(panel_xy, radius=12, fill=PANEL_COLOR)
    draw.line([(42, 52), (90, 52)], fill=GT_OUTLINE, width=4)
    draw.line([(42, 78), (90, 78)], fill=PRED_OUTLINE, width=4)
    draw.text((102, 44), 'GT', fill=TEXT_COLOR, font=font)
    draw.text((102, 70), 'Prediction', fill=TEXT_COLOR, font=font)
    draw.text((42, 98), lines[0], fill=TEXT_COLOR, font=font)
    draw.text((182, 44), lines[1], fill=TEXT_COLOR, font=font)
    draw.text((182, 70), lines[2], fill=TEXT_COLOR, font=font)


def render_sample(sample_idx, gt_boxes, pred_boxes, score_thr, bev_range,
                  canvas_size, grid_step):
    canvas = Image.new('RGBA', (canvas_size, canvas_size), BG_COLOR)
    draw = ImageDraw.Draw(canvas, 'RGBA')
    draw_grid(draw, bev_range, canvas_size, grid_step)
    draw_ego_marker(draw, bev_range, canvas_size)
    canvas = draw_boxes(
        canvas, gt_boxes, bev_range, canvas_size, GT_OUTLINE, GT_FILL)
    canvas = draw_boxes(
        canvas, pred_boxes, bev_range, canvas_size, PRED_OUTLINE, PRED_FILL)
    add_legend(canvas, sample_idx, len(gt_boxes), len(pred_boxes), score_thr)
    return canvas.convert('RGB')


def write_sample_outputs(sample_idx, out_dir, image, gt_boxes, gt_labels,
                         pred_boxes, pred_scores, pred_labels, score_thr):
    image_path = os.path.join(out_dir, f'sample_{sample_idx:06d}.png')
    meta_path = os.path.join(out_dir, f'sample_{sample_idx:06d}.json')
    image.save(image_path)

    meta = {
        'sample_idx': sample_idx,
        'gt_count': len(gt_boxes),
        'pred_count': len(pred_boxes),
        'score_threshold': score_thr,
        'gt_labels': gt_labels.tolist(),
        'pred_labels': pred_labels.tolist(),
        'pred_scores': [round(float(score), 4) for score in pred_scores.tolist()],
    }
    with open(meta_path, 'w', encoding='utf-8') as file:
        json.dump(meta, file, indent=2)
    return image_path, meta_path


def main():
    args = parse_args()
    enable_safe_inverse_fallback()

    if args.num_samples <= 0:
        raise ValueError('--num-samples must be positive')

    ensure_dir(args.out_dir)

    device = torch.device(args.device)
    cfg, dataset, model = build_model_and_dataset(
        args.config, args.checkpoint, device)

    start_idx = args.sample_idx
    end_idx = start_idx + args.num_samples
    if start_idx < 0 or start_idx >= len(dataset):
        raise IndexError(
            f'start sample_idx {start_idx} is out of range for dataset size {len(dataset)}')
    if end_idx > len(dataset):
        raise IndexError(
            f'requested samples [{start_idx}, {end_idx}) exceed dataset size {len(dataset)}')

    point_cloud_range = cfg.point_cloud_range
    bev_range = [
        point_cloud_range[0],
        point_cloud_range[1],
        point_cloud_range[3],
        point_cloud_range[4],
    ]

    batch_manifest = {
        'start_idx': start_idx,
        'num_samples': args.num_samples,
        'score_threshold': args.score_thr,
        'canvas_size': args.canvas_size,
        'copy_source_images': args.copy_source_images,
        'samples': [],
    }
    cam_names = cfg.data_config['cams']

    for ordinal, sample_idx in enumerate(range(start_idx, end_idx), start=1):
        image_path = os.path.join(args.out_dir, f'sample_{sample_idx:06d}.png')
        meta_path = os.path.join(args.out_dir, f'sample_{sample_idx:06d}.json')
        if not args.overwrite and os.path.isfile(image_path) and os.path.isfile(meta_path):
            copied_source_images = []
            if args.copy_source_images:
                copied_source_images = copy_source_images(
                    dataset.data_infos[sample_idx], cam_names, sample_idx, args.out_dir)
            print(
                f'[{ordinal}/{args.num_samples}] Skipping sample {sample_idx}: '
                f'{image_path} already exists')
            batch_manifest['samples'].append({
                'sample_idx': sample_idx,
                'status': 'skipped',
                'image_path': image_path,
                'meta_path': meta_path,
                'copied_source_images': copied_source_images,
            })
            continue

        print(f'[{ordinal}/{args.num_samples}] Processing sample {sample_idx}')

        gt_boxes, gt_labels = extract_pipeline_gt(dataset, sample_idx)
        gt_boxes, _, gt_mask = filter_boxes(gt_boxes, bev_range)
        gt_labels = gt_labels[gt_mask]

        data = prepare_data(dataset, sample_idx, device)
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)[0]['pts_bbox']

        pred_boxes = box_to_cpu(result['boxes_3d'])
        pred_scores = tensor_to_cpu(result['scores_3d'])
        pred_labels = tensor_to_cpu(result['labels_3d']).to(dtype=torch.int64)
        pred_boxes, pred_scores, pred_mask = filter_boxes(
            pred_boxes, bev_range, pred_scores, args.score_thr)
        pred_labels = pred_labels[pred_mask]

        image = render_sample(
            sample_idx,
            gt_boxes,
            pred_boxes,
            args.score_thr,
            bev_range,
            args.canvas_size,
            args.grid_step)
        image_path, meta_path = write_sample_outputs(
            sample_idx,
            args.out_dir,
            image,
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_scores,
            pred_labels,
            args.score_thr)
        copied_source_images = []
        if args.copy_source_images:
            copied_source_images = copy_source_images(
                dataset.data_infos[sample_idx], cam_names, sample_idx, args.out_dir)

        batch_manifest['samples'].append({
            'sample_idx': sample_idx,
            'status': 'saved',
            'image_path': image_path,
            'meta_path': meta_path,
            'gt_count': len(gt_boxes),
            'pred_count': len(pred_boxes),
            'copied_source_images': copied_source_images,
        })
        print(f'[{ordinal}/{args.num_samples}] Saved overlay to {image_path}')

        del data
        del result
        del image
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    batch_manifest_path = os.path.join(
        args.out_dir,
        f'batch_manifest_{start_idx:06d}_{end_idx - 1:06d}.json')
    with open(batch_manifest_path, 'w', encoding='utf-8') as file:
        json.dump(batch_manifest, file, indent=2)
    print(f'Batch manifest written to {batch_manifest_path}')


if __name__ == '__main__':
    main()
