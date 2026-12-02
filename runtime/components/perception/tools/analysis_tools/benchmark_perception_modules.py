import argparse
import json
import time
from collections import OrderedDict

import torch
from mmcv import Config
from mmcv.cnn.utils.flops_counter import add_flops_counting_methods
from mmcv.parallel import scatter
from mmcv.runner import load_checkpoint, wrap_fp16_model

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_detector
from tools.misc.fuse_conv_bn import fuse_module


def enable_safe_inverse_fallback():
    """Use CPU inverse for CUDA tensors on older CUDA/Torch stacks."""
    original_torch_inverse = torch.inverse
    original_tensor_inverse = torch.Tensor.inverse

    def safe_torch_inverse(input_tensor, *args, **kwargs):
        if input_tensor.is_cuda:
            return original_torch_inverse(
                input_tensor.cpu(), *args, **kwargs).to(input_tensor.device)
        try:
            return original_torch_inverse(input_tensor, *args, **kwargs)
        except RuntimeError as err:
            if 'CUSOLVER_STATUS_INTERNAL_ERROR' not in str(err):
                raise
            return original_torch_inverse(
                input_tensor.cpu(), *args, **kwargs).to(input_tensor.device)

    def safe_tensor_inverse(input_tensor):
        if input_tensor.is_cuda:
            return original_tensor_inverse(input_tensor.cpu()).to(
                input_tensor.device)
        try:
            return original_tensor_inverse(input_tensor)
        except RuntimeError as err:
            if 'CUSOLVER_STATUS_INTERNAL_ERROR' not in str(err):
                raise
            return original_tensor_inverse(input_tensor.cpu()).to(
                input_tensor.device)

    torch.inverse = safe_torch_inverse
    torch.Tensor.inverse = safe_tensor_inverse


class ModuleTimer:

    def __init__(self, use_cuda):
        self.use_cuda = use_cuda
        self.totals_ms = OrderedDict()
        self.counts = OrderedDict()

    def reset(self):
        self.totals_ms = OrderedDict()
        self.counts = OrderedDict()

    def add(self, name, elapsed_ms):
        if name not in self.totals_ms:
            self.totals_ms[name] = 0.0
            self.counts[name] = 0
        self.totals_ms[name] += float(elapsed_ms)
        self.counts[name] += 1

    def wrap(self, obj, attr_name, metric_name=None):
        metric_name = metric_name or attr_name
        original = getattr(obj, attr_name)

        def wrapped(*args, **kwargs):
            if self.use_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            output = original(*args, **kwargs)
            if self.use_cuda:
                torch.cuda.synchronize()
            self.add(metric_name, (time.perf_counter() - start) * 1000.0)
            return output

        setattr(obj, attr_name, wrapped)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Benchmark Perception module-wise inference latency.')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument(
        '--disable-module-timers',
        action='store_true',
        help='Only measure end-to-end latency without module wrappers.')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Fuse conv and batchnorm for inference benchmark.')
    parser.add_argument(
        '--profile-flops',
        action='store_true',
        help='Profile one real batch with the MMCV FLOPs counter.')
    parser.add_argument('--output', help='optional json output path')
    return parser.parse_args()


def build_model_and_loader(cfg, checkpoint, fuse_conv_bn=False):
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False)

    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, checkpoint, map_location='cpu')
    if fuse_conv_bn:
        model = fuse_module(model)
    model.cuda()
    model.eval()
    return model, data_loader


def instrument_model(model, timer):
    timer.wrap(model, 'prepare_inputs')
    timer.wrap(model, 'image_encoder')
    timer.wrap(model, 'bev_encoder')

    view_transformer = model.img_view_transformer
    timer.wrap(view_transformer, 'get_mlp_input')
    timer.wrap(view_transformer, 'forward', 'rcsample_total')
    timer.wrap(view_transformer.depth_net, 'forward', 'depth_net')
    timer.wrap(view_transformer, 'get_sample_coor')

    if hasattr(model, 'pre_process_net'):
        timer.wrap(model.pre_process_net, 'forward', 'pre_process')

    timer.wrap(model.pts_bbox_head, 'forward', 'bbox_head_forward')
    timer.wrap(model.pts_bbox_head, 'get_bboxes', 'bbox_decode_nms')


def format_results(timer, total_ms_per_sample, measured_samples,
                   num_input_images, num_frames):
    if not timer.totals_ms:
        results = OrderedDict()
        results['measured_samples'] = measured_samples
        results['num_input_images_per_sample'] = num_input_images
        results['num_frames_per_sample'] = num_frames
        results['num_cameras_per_frame'] = num_input_images // num_frames
        results['total_ms_per_sample'] = total_ms_per_sample
        results['ms_per_raw_input_image'] = total_ms_per_sample / num_input_images
        results['ms_per_current_frame_6cam_set'] = (
            total_ms_per_sample / (num_input_images // num_frames))
        results['modules_ms_per_sample'] = OrderedDict()
        results['module_call_counts'] = OrderedDict()
        return results

    per_sample = OrderedDict()
    for name, total_ms in timer.totals_ms.items():
        per_sample[name] = total_ms / measured_samples

    rcsample_other = (
        per_sample.get('rcsample_total', 0.0)
        - per_sample.get('depth_net', 0.0)
        - per_sample.get('get_sample_coor', 0.0))
    bbox_total = (
        per_sample.get('bbox_head_forward', 0.0)
        + per_sample.get('bbox_decode_nms', 0.0))

    component_sum = (
        per_sample.get('prepare_inputs', 0.0)
        + per_sample.get('get_mlp_input', 0.0)
        + per_sample.get('image_encoder', 0.0)
        + per_sample.get('rcsample_total', 0.0)
        + per_sample.get('pre_process', 0.0)
        + per_sample.get('bev_encoder', 0.0)
        + bbox_total)
    framework_misc = total_ms_per_sample - component_sum

    raw_image_ms = total_ms_per_sample / num_input_images
    key_frame_image_ms = total_ms_per_sample / (num_input_images // num_frames)

    results = OrderedDict()
    results['measured_samples'] = measured_samples
    results['num_input_images_per_sample'] = num_input_images
    results['num_frames_per_sample'] = num_frames
    results['num_cameras_per_frame'] = num_input_images // num_frames
    results['total_ms_per_sample'] = total_ms_per_sample
    results['ms_per_raw_input_image'] = raw_image_ms
    results['ms_per_current_frame_6cam_set'] = key_frame_image_ms
    results['modules_ms_per_sample'] = OrderedDict([
        ('prepare_inputs', per_sample.get('prepare_inputs', 0.0)),
        ('get_mlp_input', per_sample.get('get_mlp_input', 0.0)),
        ('image_encoder', per_sample.get('image_encoder', 0.0)),
        ('depth_net', per_sample.get('depth_net', 0.0)),
        ('get_sample_coor', per_sample.get('get_sample_coor', 0.0)),
        ('rcsample_other', rcsample_other),
        ('rcsample_total', per_sample.get('rcsample_total', 0.0)),
        ('pre_process', per_sample.get('pre_process', 0.0)),
        ('bev_encoder', per_sample.get('bev_encoder', 0.0)),
        ('bbox_head_forward', per_sample.get('bbox_head_forward', 0.0)),
        ('bbox_decode_nms', per_sample.get('bbox_decode_nms', 0.0)),
        ('bbox_total', bbox_total),
        ('framework_misc', framework_misc),
    ])
    results['module_call_counts'] = timer.counts
    return results


def main():
    args = parse_args()
    enable_safe_inverse_fallback()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    cfg = Config.fromfile(args.config)
    model, data_loader = build_model_and_loader(
        cfg, args.checkpoint, fuse_conv_bn=args.fuse_conv_bn)
    complexity = None
    if args.profile_flops:
        profile_data = scatter(next(iter(data_loader)), [0])[0]
        flops_model = add_flops_counting_methods(model)
        flops_model.eval()
        flops_model.start_flops_count()
        with torch.inference_mode():
            flops_model(return_loss=False, rescale=True, **profile_data)
        flops_count, trainable_params = (
            flops_model.compute_average_flops_cost()
        )
        flops_count *= flops_model.__batch_counter__
        flops_model.stop_flops_count()
        complexity = OrderedDict([
            ('flops', float(flops_count)),
            ('flops_g', float(flops_count / 1e9)),
            ('trainable_params', int(trainable_params)),
            ('trainable_params_m', float(trainable_params / 1e6)),
            (
                'registered_params',
                int(sum(param.numel() for param in model.parameters())),
            ),
            (
                'registered_params_m',
                float(
                    sum(param.numel() for param in model.parameters()) / 1e6
                ),
            ),
        ])
    timer = ModuleTimer(use_cuda=torch.cuda.is_available())
    if not args.disable_module_timers:
        instrument_model(model, timer)

    measured_samples = 0
    total_ms_acc = 0.0
    num_input_images = None
    num_frames = getattr(model, 'num_frame', None)

    for sample_idx, data in enumerate(data_loader):
        data = scatter(data, [0])[0]
        if num_input_images is None:
            num_input_images = int(data['img_inputs'][0][0].shape[1])
        if num_frames is None:
            num_frames = 1

        with torch.inference_mode():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(return_loss=False, rescale=True, **data)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_ms = (time.perf_counter() - start) * 1000.0

        if sample_idx + 1 == args.warmup:
            timer.reset()
            total_ms_acc = 0.0
            measured_samples = 0
            continue

        if sample_idx + 1 > args.warmup:
            total_ms_acc += total_ms
            measured_samples += 1

        if measured_samples >= args.samples:
            break

    total_ms_per_sample = total_ms_acc / measured_samples
    results = format_results(
        timer=timer,
        total_ms_per_sample=total_ms_per_sample,
        measured_samples=measured_samples,
        num_input_images=num_input_images,
        num_frames=num_frames)
    if complexity is not None:
        results['complexity'] = complexity

    print(json.dumps(results, indent=2))
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as file:
            json.dump(results, file, indent=2)


if __name__ == '__main__':
    main()
