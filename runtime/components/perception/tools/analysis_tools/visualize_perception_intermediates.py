import argparse
import gc
import json
import os
from types import MethodType

import mmcv
import numpy as np
import torch
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint, wrap_fp16_model
from PIL import Image, ImageDraw

import mmdet
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

try:
    from matplotlib import cm
except ImportError as exc:
    raise RuntimeError('matplotlib is required for visualization') from exc

if mmdet.__version__ > '2.23.0':
    from mmdet.utils import compat_cfg, setup_multi_processes
else:
    from mmdet3d.utils import compat_cfg, setup_multi_processes


IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def enable_safe_inverse_fallback():
    """Use CPU inverse for CUDA tensors to avoid old CUDA stack issues."""
    original_torch_inverse = torch.inverse
    original_tensor_inverse = torch.Tensor.inverse

    def safe_torch_inverse(input_tensor, *args, **kwargs):
        if input_tensor.is_cuda:
            return original_torch_inverse(
                input_tensor.cpu(), *args, **kwargs).to(input_tensor.device)
        return original_torch_inverse(input_tensor, *args, **kwargs)

    def safe_tensor_inverse(input_tensor):
        if input_tensor.is_cuda:
            return original_tensor_inverse(input_tensor.cpu()).to(
                input_tensor.device)
        return original_tensor_inverse(input_tensor)

    torch.inverse = safe_torch_inverse
    torch.Tensor.inverse = safe_tensor_inverse


def parse_args():
    parser = argparse.ArgumentParser(
        description='Visualize Perception intermediate features.')
    parser.add_argument('config', help='config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--sample-idx',
        type=int,
        default=0,
        help='starting validation sample index to visualize')
    parser.add_argument(
        '--num-samples',
        type=int,
        default=1,
        help='number of consecutive validation samples to visualize')
    parser.add_argument(
        '--out-dir',
        default='work_dirs/perception-r50-nuimage-cbgs/intermediate_vis',
        help='directory to save visualizations')
    parser.add_argument(
        '--device',
        default='cuda:0',
        help='device used for inference')
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='re-generate outputs even if the sample directory already exists')
    return parser.parse_args()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def resolve_nuscenes_root(repo_root):
    linked_root = os.path.join(repo_root, 'data', 'nuscenes')
    if os.path.islink(linked_root):
        resolved = os.path.realpath(linked_root)
        if os.path.isdir(resolved):
            return resolved
    for fallback in ('/data/nuscene', '/workspace/data/nuscene'):
        if os.path.isdir(fallback):
            return fallback
    raise FileNotFoundError(
        f'Could not resolve nuScenes root from {linked_root}')


def rewrite_dataset_paths(obj, old_prefix, new_prefix):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str) and value.startswith(old_prefix):
                suffix = value[len(old_prefix):].lstrip('/\\')
                obj[key] = os.path.join(new_prefix, suffix)
            else:
                rewrite_dataset_paths(value, old_prefix, new_prefix)
    elif isinstance(obj, list):
        for item in obj:
            rewrite_dataset_paths(item, old_prefix, new_prefix)


def rewrite_string_prefixes(obj, replacements):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str):
                for old_prefix, new_prefix in replacements:
                    if value.startswith(old_prefix):
                        suffix = value[len(old_prefix):].lstrip('/\\')
                        obj[key] = os.path.join(new_prefix, suffix)
                        break
            else:
                rewrite_string_prefixes(value, replacements)
    elif isinstance(obj, list):
        for item in obj:
            rewrite_string_prefixes(item, replacements)


def canonicalize_nuscenes_path(path, nuscenes_root):
    if not isinstance(path, str):
        return path
    normalized = path.replace('\\', '/')
    markers = (
        'samples/',
        'sweeps/',
        'maps/',
        'v1.0-',
    )
    for marker in markers:
        if marker in normalized:
            suffix = normalized.split(marker, 1)[1]
            return os.path.join(nuscenes_root, marker.rstrip('/'), suffix)
    return path


def canonicalize_data_info_paths(obj, nuscenes_root):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str):
                obj[key] = canonicalize_nuscenes_path(value, nuscenes_root)
            else:
                canonicalize_data_info_paths(value, nuscenes_root)
    elif isinstance(obj, list):
        for item in obj:
            canonicalize_data_info_paths(item, nuscenes_root)


def normalize_map(array):
    array = np.asarray(array, dtype=np.float32)
    if array.size == 0:
        return np.zeros((1, 1), dtype=np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros_like(array, dtype=np.float32)
    valid = array[finite]
    lo = np.percentile(valid, 1)
    hi = np.percentile(valid, 99)
    if hi <= lo:
        lo = float(valid.min())
        hi = float(valid.max())
    if hi <= lo:
        return np.zeros_like(array, dtype=np.float32)
    clipped = np.clip(array, lo, hi)
    norm = (clipped - lo) / (hi - lo)
    norm[~finite] = 0
    return norm


def heatmap_image(array, cmap_name='turbo'):
    norm = normalize_map(array)
    color = cm.get_cmap(cmap_name)(norm)[..., :3]
    return Image.fromarray((color * 255).astype(np.uint8))


def feature_to_heatmap(feature):
    feature = np.asarray(feature, dtype=np.float32)
    if feature.ndim != 3:
        raise ValueError(f'Expected CHW feature map, got shape {feature.shape}')
    magnitude = np.linalg.norm(feature, axis=0)
    return heatmap_image(np.log1p(magnitude))


def inverse_normalize_image(tensor):
    image = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    image = image * IMAGENET_STD + IMAGENET_MEAN
    image = np.clip(image, 0, 255).astype(np.uint8)
    return Image.fromarray(image)


def labeled_grid(images, labels, cols=3, pad=8):
    if not images:
        return Image.new('RGB', (1, 1), color='white')
    max_w = max(img.width for img in images)
    max_h = max(img.height for img in images)
    label_h = 22
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new(
        'RGB',
        (cols * max_w + (cols + 1) * pad,
         rows * (max_h + label_h) + (rows + 1) * pad),
        color='white')
    draw = ImageDraw.Draw(canvas)
    for idx, (img, label) in enumerate(zip(images, labels)):
        row = idx // cols
        col = idx % cols
        x = pad + col * (max_w + pad)
        y = pad + row * (max_h + label_h + pad)
        if img.size != (max_w, max_h):
            img = img.resize((max_w, max_h), Image.BILINEAR)
        canvas.paste(img, (x, y))
        draw.text((x, y + max_h + 2), label, fill='black')
    return canvas


def save_current_images(images, cam_names, out_dir):
    ensure_dir(out_dir)
    image_list = []
    labels = []
    for cam_name, image in zip(cam_names, images[0]):
        pil_image = inverse_normalize_image(image)
        image_list.append(pil_image)
        labels.append(cam_name)
        pil_image.save(os.path.join(out_dir, f'{cam_name}.png'))
    labeled_grid(image_list, labels).save(os.path.join(out_dir, 'grid.png'))


def save_camera_features(features, cam_names, out_dir, prefix):
    ensure_dir(out_dir)
    manifest = {}
    for scale_idx, feature_scale in enumerate(features):
        scale_dir = os.path.join(out_dir, f'scale_{scale_idx}')
        ensure_dir(scale_dir)
        heatmaps = []
        labels = []
        feature_scale = feature_scale[0]
        manifest[f'scale_{scale_idx}'] = list(feature_scale.shape)
        for cam_name, feature in zip(cam_names, feature_scale):
            heatmap = feature_to_heatmap(feature.numpy())
            heatmap.save(os.path.join(scale_dir, f'{cam_name}.png'))
            heatmaps.append(heatmap)
            labels.append(cam_name)
        labeled_grid(heatmaps, labels).save(
            os.path.join(scale_dir, f'{prefix}_grid.png'))
    return manifest


def save_context_features(context, context_dims, cam_names, out_dir):
    ensure_dir(out_dir)
    batch_size, num_cams = context_dims
    context = context.view(batch_size, num_cams, *context.shape[1:])
    heatmaps = []
    labels = []
    for cam_name, feature in zip(cam_names, context[0]):
        heatmap = feature_to_heatmap(feature.numpy())
        heatmap.save(os.path.join(out_dir, f'{cam_name}.png'))
        heatmaps.append(heatmap)
        labels.append(cam_name)
    labeled_grid(heatmaps, labels).save(os.path.join(out_dir, 'context_grid.png'))
    return list(context.shape)


def save_bev_outputs(bev_feat, bev_coor, frustum_feat, cam_names, out_dir):
    ensure_dir(out_dir)
    manifest = {}

    bev_feature = feature_to_heatmap(bev_feat[0].numpy())
    bev_feature.save(os.path.join(out_dir, 'geometric_bev_feature.png'))
    manifest['geometric_bev_feature_shape'] = list(bev_feat.shape)

    frustum_shape = frustum_feat.shape
    _, _, depth_bins, feat_width = frustum_shape
    coor = bev_coor[0].numpy()
    valid = (
        (coor[..., 0] >= 0) & (coor[..., 0] <= feat_width - 1) &
        (coor[..., 1] >= 0) & (coor[..., 1] <= depth_bins - 1)
    )

    valid_count = heatmap_image(valid.sum(axis=0).astype(np.float32), cmap_name='viridis')
    valid_count.save(os.path.join(out_dir, 'geometric_bev_valid_count.png'))

    valid_images = []
    labels = []
    for cam_name, valid_map in zip(cam_names, valid):
        image = heatmap_image(valid_map.astype(np.float32), cmap_name='viridis')
        image.save(os.path.join(out_dir, f'valid_{cam_name}.png'))
        valid_images.append(image)
        labels.append(cam_name)
    labeled_grid(valid_images, labels).save(
        os.path.join(out_dir, 'geometric_bev_valid_grid.png'))

    manifest['geometric_bev_coor_shape'] = list(bev_coor.shape)
    manifest['frustum_feat_shape'] = list(frustum_feat.shape)
    return manifest


def build_model_and_dataset(config_path, checkpoint_path, device):
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '..'))
    os.chdir(repo_root)
    cfg = mmcv.Config.fromfile(config_path)
    nuscenes_root = resolve_nuscenes_root(repo_root)
    rewrite_dataset_paths(cfg._cfg_dict, 'data/nuscenes/', nuscenes_root)
    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True

    dataset = build_dataset(cfg.data.test)
    dataset.data_root = nuscenes_root
    rewrite_string_prefixes(
        dataset.data_infos,
        [
            ('data/nuscenes/', nuscenes_root),
            ('/workspace/data/nuscene/', nuscenes_root),
            ('/data/nuscene/', nuscenes_root),
            ('D:\\experiment\\data\\nuscene\\', 'D:\\data\\nuscene'),
        ])
    canonicalize_data_info_paths(dataset.data_infos, nuscenes_root)
    first_cam = next(iter(dataset.data_infos[0]['cams'].values()))
    print(f'Using nuScenes root: {nuscenes_root}')
    print(f'First camera path: {first_cam["data_path"]}')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, checkpoint_path, map_location='cpu')
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES
    model.cfg = cfg
    model.to(device)
    model.eval()
    return cfg, dataset, model


def prepare_data(dataset, sample_idx, device):
    data = dataset[sample_idx]
    data = collate([data], samples_per_gpu=1)
    if device.type == 'cuda':
        data = scatter(data, [device.index])[0]
    else:
        raise RuntimeError('This visualization script expects a CUDA device.')
    return data


def register_capture_hooks(model, captures):
    originals = {}
    cam_names = model.cfg.data_config['cams']
    captures['cam_names'] = cam_names

    originals['image_encoder'] = model.image_encoder

    def wrapped_image_encoder(self, img):
        outputs = originals['image_encoder'](img)
        if 'current_images' not in captures:
            captures['current_images'] = img.detach().cpu()
            captures['image_encoder'] = [feat.detach().cpu() for feat in outputs[0]]
        return outputs

    model.image_encoder = MethodType(wrapped_image_encoder, model)

    view_transformer = model.img_view_transformer
    originals['depth_net_forward'] = view_transformer.depth_net.forward

    def wrapped_depth_net_forward(self, x, mlp_input, stereo_metas=None):
        outputs = originals['depth_net_forward'](x, mlp_input, stereo_metas)
        if 'context' not in captures:
            captures['context'] = outputs[1].detach().cpu()
            captures['context_dims'] = tuple(mlp_input.shape[:2])
        return outputs

    view_transformer.depth_net.forward = MethodType(
        wrapped_depth_net_forward, view_transformer.depth_net)

    originals['get_sample_coor'] = view_transformer.get_sample_coor

    def wrapped_get_sample_coor(self, *args, **kwargs):
        coor = originals['get_sample_coor'](*args, **kwargs)
        if 'bev_coor' not in captures:
            captures['bev_coor'] = coor.detach().cpu()
        return coor

    view_transformer.get_sample_coor = MethodType(
        wrapped_get_sample_coor, view_transformer)

    originals['view_transformer_forward'] = view_transformer.forward

    def wrapped_view_transformer_forward(self, input, frame_id):
        bev_feat, curr_data = originals['view_transformer_forward'](input, frame_id)
        if 'bev_feat' not in captures:
            captures['bev_feat'] = bev_feat.detach().cpu()
            captures['frustum_feat'] = curr_data['frustum_feat'].detach().cpu()
        return bev_feat, curr_data

    view_transformer.forward = MethodType(
        wrapped_view_transformer_forward, view_transformer)

    return originals


def restore_capture_hooks(model, originals):
    model.image_encoder = originals['image_encoder']
    view_transformer = model.img_view_transformer
    view_transformer.depth_net.forward = originals['depth_net_forward']
    view_transformer.get_sample_coor = originals['get_sample_coor']
    view_transformer.forward = originals['view_transformer_forward']


def write_sample_outputs(sample_idx, captures, out_dir):
    sample_out_dir = os.path.join(out_dir, f'sample_{sample_idx:06d}')
    ensure_dir(sample_out_dir)

    required_keys = (
        'cam_names',
        'current_images',
        'image_encoder',
        'context',
        'context_dims',
        'bev_feat',
        'bev_coor',
        'frustum_feat',
    )
    missing_keys = [key for key in required_keys if key not in captures]
    if missing_keys:
        raise RuntimeError(
            f'Failed to capture required outputs for sample {sample_idx}: {missing_keys}')

    manifest = {
        'sample_idx': sample_idx,
        'cam_names': captures['cam_names'],
    }

    input_dir = os.path.join(sample_out_dir, 'processed_inputs')
    save_current_images(captures['current_images'], captures['cam_names'], input_dir)
    manifest['processed_input_shape'] = list(captures['current_images'].shape)

    image_encoder_dir = os.path.join(sample_out_dir, 'image_encoder')
    manifest['image_encoder'] = save_camera_features(
        captures['image_encoder'],
        captures['cam_names'],
        image_encoder_dir,
        prefix='image_encoder')

    context_dir = os.path.join(sample_out_dir, 'context_feature')
    manifest['context'] = save_context_features(
        captures['context'],
        captures['context_dims'],
        captures['cam_names'],
        context_dir)

    bev_dir = os.path.join(sample_out_dir, 'geometric_bev')
    manifest['geometric_bev'] = save_bev_outputs(
        captures['bev_feat'],
        captures['bev_coor'],
        captures['frustum_feat'],
        captures['cam_names'],
        bev_dir)

    manifest_path = os.path.join(sample_out_dir, 'manifest.json')
    with open(manifest_path, 'w', encoding='utf-8') as file:
        json.dump(manifest, file, indent=2)

    return sample_out_dir, manifest_path


def run_single_sample(model, dataset, sample_idx, device):
    data = prepare_data(dataset, sample_idx, device)
    captures = {'sample_idx': sample_idx}
    originals = register_capture_hooks(model, captures)
    try:
        with torch.no_grad():
            _ = model(return_loss=False, rescale=True, **data)
    finally:
        restore_capture_hooks(model, originals)
    return captures


def main():
    args = parse_args()
    enable_safe_inverse_fallback()

    if args.num_samples <= 0:
        raise ValueError('--num-samples must be positive')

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

    ensure_dir(args.out_dir)
    batch_manifest = {
        'start_idx': start_idx,
        'num_samples': args.num_samples,
        'samples': [],
    }

    for ordinal, sample_idx in enumerate(range(start_idx, end_idx), start=1):
        sample_out_dir = os.path.join(args.out_dir, f'sample_{sample_idx:06d}')
        manifest_path = os.path.join(sample_out_dir, 'manifest.json')
        if not args.overwrite and os.path.isfile(manifest_path):
            print(
                f'[{ordinal}/{args.num_samples}] Skipping sample {sample_idx}: '
                f'{manifest_path} already exists')
            batch_manifest['samples'].append({
                'sample_idx': sample_idx,
                'status': 'skipped',
                'manifest_path': manifest_path,
            })
            continue

        print(f'[{ordinal}/{args.num_samples}] Processing sample {sample_idx}')
        captures = run_single_sample(model, dataset, sample_idx, device)
        sample_out_dir, manifest_path = write_sample_outputs(
            sample_idx, captures, args.out_dir)
        batch_manifest['samples'].append({
            'sample_idx': sample_idx,
            'status': 'saved',
            'manifest_path': manifest_path,
        })
        print(f'[{ordinal}/{args.num_samples}] Saved visualizations to {sample_out_dir}')

        del captures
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
