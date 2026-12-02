# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import time
from collections import OrderedDict

import torch
from mmcv import Config, DictAction
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model
import sys
sys.path.append('.')
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from projects.mmdet3d_plugin.datasets import custom_build_dataset
from mmdet.models import build_detector
from mmcv.cnn.utils.flops_counter import add_flops_counting_methods
from mmcv.parallel import scatter

COMPONENT_LABELS = OrderedDict(
    [
        ("backbone", "Backbone Extractor"),
        ("perception", "Perception (BEV/Det)"),
        ("diffusion", "Diffusion Decoder"),
        ("post", "Post-processing"),
    ]
)


def parse_args():
    parser = argparse.ArgumentParser(description='MMDet benchmark a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('--checkpoint', default=None, help='checkpoint file')
    parser.add_argument('--samples', default=1000, type=int, help='samples to benchmark')
    parser.add_argument(
        '--log-interval', default=50, type=int, help='interval of logging')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override config settings, for example data.val.ann_file=...')
    args = parser.parse_args()
    return args


def get_max_memory(model):
    device = getattr(model, 'output_device', None)
    mem = torch.cuda.max_memory_allocated(device=device)
    mem_mb = torch.tensor([int(mem / (1024 * 1024))],
        dtype=torch.int,
        device=device)
    return mem_mb.item()


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_block(fn):
    sync_cuda()
    start_time = time.perf_counter()
    result = fn()
    sync_cuda()
    return result, time.perf_counter() - start_time


def init_component_times():
    return OrderedDict(
        (label, 0.0) for label in COMPONENT_LABELS.values()
    )


def add_component_times(total_times, component_times):
    if total_times is None:
        total_times = init_component_times()
    for name, value in component_times.items():
        if name not in total_times:
            total_times[name] = 0.0
        total_times[name] += value
    return total_times


def print_component_breakdown(total_time, num_samples, component_times):
    if num_samples <= 0 or component_times is None:
        return

    avg_total_ms = total_time / num_samples * 1000
    overall_fps = num_samples / total_time
    print('--- Component Latency Breakdown ---')
    print(f'Overall FPS (E2E):      {overall_fps:>7.1f} fps')
    print(f'Average Total Time/img: {avg_total_ms:>7.1f} ms')
    for idx, (name, value) in enumerate(component_times.items(), start=1):
        avg_ms = value / num_samples * 1000
        ratio = value / total_time * 100 if total_time > 0 else 0.0
        print(f'{idx}. {name}: {avg_ms:.1f} ms ({ratio:.1f}%)')


def run_profiled_inference(model, data):
    module = model.module if hasattr(model, 'module') else model
    head = getattr(module, 'head', None)
    if head is None or not hasattr(module, 'extract_feat'):
        _, elapsed = measure_block(
            lambda: model(return_loss=False, rescale=True, **data)
        )
        return elapsed, None

    task_config = getattr(head, 'task_config', {})
    with_det = task_config.get('with_det', False) and hasattr(head, 'det_head')
    with_map = task_config.get('with_map', False) and hasattr(head, 'map_head')
    with_motion_plan = task_config.get(
        'with_motion_plan', False
    ) and hasattr(head, 'motion_plan_head')
    if not (with_det or with_map or with_motion_plan):
        _, elapsed = measure_block(
            lambda: model(return_loss=False, rescale=True, **data)
        )
        return elapsed, None

    gpu_id = getattr(model, 'output_device', 0)
    data, scatter_time = measure_block(lambda: scatter(data, [gpu_id])[0])

    component_times = init_component_times()
    feature_maps, backbone_time = measure_block(
        lambda: module.extract_feat(data['img'], metas=data)
    )
    component_times[COMPONENT_LABELS['backbone']] = scatter_time + backbone_time

    det_output = None
    map_output = None
    motion_output = None
    planning_output = None

    perception_time = 0.0
    diffusion_time = 0.0

    if with_det:
        det_output, elapsed = measure_block(lambda: head.det_head(feature_maps, data))
        perception_time += elapsed
    if with_map:
        map_output, elapsed = measure_block(lambda: head.map_head(feature_maps, data))
        perception_time += elapsed

    if with_motion_plan:
        motion_head = head.motion_plan_head
        if hasattr(motion_head, 'enable_benchmark_profile'):
            previous_profile_flag = motion_head.enable_benchmark_profile
            motion_head.enable_benchmark_profile = True
            try:
                motion_output, planning_output = motion_head(
                    det_output,
                    map_output,
                    feature_maps,
                    data,
                    head.det_head.anchor_encoder,
                    head.det_head.instance_bank.mask,
                    head.det_head.instance_bank.anchor_handler,
                )
            finally:
                motion_head.enable_benchmark_profile = previous_profile_flag
            profile = getattr(motion_head, 'latest_benchmark_profile', None) or {}
            perception_time += profile.get('interact_time', 0.0)
            diffusion_time += profile.get('diffusion_time', 0.0)
            cmd_fixed_mlp_time = profile.get(
                'policy_cmd_fixed_mlp_calib_time', 0.0
            )
            behavior_fixed_mlp_time = profile.get(
                'policy_behavior_fixed_mlp_calib_time', 0.0
            )
            if cmd_fixed_mlp_time > 0:
                component_times['Policy Command Fixed-MLP'] = cmd_fixed_mlp_time
            if behavior_fixed_mlp_time > 0:
                component_times['Policy Behavior Fixed-MLP'] = (
                    behavior_fixed_mlp_time
                )
            if cmd_fixed_mlp_time + behavior_fixed_mlp_time > 0:
                component_times['Policy Fixed-MLP Total'] = (
                    cmd_fixed_mlp_time + behavior_fixed_mlp_time
                )
        else:
            (motion_output, planning_output), elapsed = measure_block(
                lambda: motion_head(
                    det_output,
                    map_output,
                    feature_maps,
                    data,
                    head.det_head.anchor_encoder,
                    head.det_head.instance_bank.mask,
                    head.det_head.instance_bank.anchor_handler,
                )
            )
            diffusion_time += elapsed

    component_times[COMPONENT_LABELS['perception']] = perception_time
    component_times[COMPONENT_LABELS['diffusion']] = diffusion_time

    _, post_time = measure_block(
        lambda: head.post_process(
            (det_output, map_output, motion_output, planning_output),
            data,
        )
    )
    component_times[COMPONENT_LABELS['post']] = post_time
    total_time = sum(component_times.values())
    return total_time, component_times


def main():
    args = parse_args()
    get_flops_params(args)
    get_mem_fps(args)


def get_mem_fps(args):
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True

    # build the dataloader
    # TODO: support multiple images per gpu (only minor changes are needed)
    print(cfg.data.test)
    dataset = custom_build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=False,
        shuffle=False)

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    if args.checkpoint is not None:
        load_checkpoint(model, args.checkpoint, map_location='cpu')
    # if args.fuse_conv_bn:
    #     model = fuse_module(model)

    model = MMDataParallel(model, device_ids=[0])

    model.eval()

    # the first several iterations may be very slow so skip them
    num_warmup = min(5, max(args.samples - 1, 0))
    pure_inf_time = 0
    num_measured = 0

    # benchmark with several samples and take the average
    max_memory = 0
    component_time_totals = None
    for i, data in enumerate(data_loader):
        with torch.no_grad():
            elapsed, component_times = run_profiled_inference(model, data)
            max_memory = max(max_memory, get_max_memory(model))

        if i >= num_warmup:
            num_measured += 1
            pure_inf_time += elapsed
            if component_times is not None:
                component_time_totals = add_component_times(
                    component_time_totals, component_times
                )
            if (i + 1) % args.log_interval == 0:
                fps = num_measured / pure_inf_time
                print(f'Done image [{i + 1:<3}/ {args.samples}], '
                      f'fps: {fps:.1f} img / s, '
                      f"gpu mem: {max_memory} M")

        if (i + 1) == args.samples:
            fps = num_measured / pure_inf_time
            print(f'Overall fps: {fps:.1f} img / s')
            print_component_breakdown(
                pure_inf_time,
                num_measured,
                component_time_totals,
            )
            break


def get_flops_params(args):
    gpu_id = 0
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    dataset = custom_build_dataset(cfg.data.val)
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
    )
    data_iter = dataloader.__iter__()
    data = next(data_iter)
    data = scatter(data, [gpu_id])[0]

    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    if args.checkpoint is not None:
        load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = model.cuda(gpu_id)
    model.eval()

    bilinear_flops = 11
    num_key_pts_det = (
        cfg.model["head"]['det_head']["deformable_model"]["kps_generator"]["num_learnable_pts"]
        + len(cfg.model["head"]['det_head']["deformable_model"]["kps_generator"]["fix_scale"])
    )
    deformable_agg_flops_det = (
        cfg.num_decoder
        * cfg.embed_dims
        * cfg.num_levels
        * cfg.model["head"]['det_head']["instance_bank"]["num_anchor"]
        * cfg.model["head"]['det_head']["deformable_model"]["num_cams"]
        * num_key_pts_det
        * bilinear_flops
    )
    num_key_pts_map = (
        cfg.model["head"]['map_head']["deformable_model"]["kps_generator"]["num_learnable_pts"]
        + len(cfg.model["head"]['map_head']["deformable_model"]["kps_generator"]["fix_height"])
    ) * cfg.model["head"]['map_head']["deformable_model"]["kps_generator"]["num_sample"]
    deformable_agg_flops_map = (
        cfg.num_decoder
        * cfg.embed_dims
        * cfg.num_levels
        * cfg.model["head"]['map_head']["instance_bank"]["num_anchor"]
        * cfg.model["head"]['map_head']["deformable_model"]["num_cams"]
        * num_key_pts_map
        * bilinear_flops
    )
    deformable_agg_flops = deformable_agg_flops_det + deformable_agg_flops_map

    split_complexity = None
    for module in ["total", "img_backbone", "img_neck", "head"]:
        if module != "total":
            flops_model = add_flops_counting_methods(getattr(model, module))
        else:
            flops_model = add_flops_counting_methods(model)
        flops_model.eval()
        flops_model.start_flops_count()
        
        if module == "img_backbone":
            flops_model(data["img"].flatten(0, 1))
        elif module == "img_neck":
            flops_model(model.img_backbone(data["img"].flatten(0, 1)))
        elif module == "head":
            flops_model(model.extract_feat(data["img"], metas=data), data)
        else:
            flops_model(**data)
        if module == "total":
            motion_plan_head = model.head.motion_plan_head
            planning_flops = sum(
                getattr(child, "__flops__", 0)
                for child in motion_plan_head.modules()
            )
            total_registered_params = sum(
                param.numel() for param in model.parameters()
            )
            planning_registered_params = sum(
                param.numel() for param in motion_plan_head.parameters()
            )
        flops_count, params_count = flops_model.compute_average_flops_cost()
        flops_count *= flops_model.__batch_counter__
        flops_model.stop_flops_count()
        if module == "head" or module == "total":
            flops_count += deformable_agg_flops
        if module == "total":
            total_flops = flops_count
            total_params = params_count
            perception_flops = total_flops - planning_flops
            perception_registered_params = (
                total_registered_params - planning_registered_params
            )
            split_complexity = (
                perception_flops,
                planning_flops,
                perception_registered_params,
                planning_registered_params,
                total_registered_params,
            )
        print(
            f"{module:<13} complexity: "
            f"FLOPs={flops_count/ 10.**9:>8.4f} G / {flops_count/total_flops*100:>6.2f}%, "
            f"Params={params_count/10**6:>8.4f} M / {params_count/total_params*100:>6.2f}%."
        )
    if split_complexity is not None:
        (
            perception_flops,
            planning_flops,
            perception_params,
            planning_params,
            registered_params,
        ) = split_complexity
        print("--- Additive Perception / Planning Complexity ---")
        print(
            "perception complexity: "
            f"FLOPs={perception_flops / 1e9:.4f} G, "
            f"Params={perception_params / 1e6:.4f} M"
        )
        print(
            "planning   complexity: "
            f"FLOPs={planning_flops / 1e9:.4f} G, "
            f"Params={planning_params / 1e6:.4f} M"
        )
        print(
            "split sum  complexity: "
            f"FLOPs={(perception_flops + planning_flops) / 1e9:.4f} G, "
            f"Params={(perception_params + planning_params) / 1e6:.4f} M"
        )
        print(
            "trainable params (legacy profiler convention): "
            f"{total_params / 1e6:.4f} M; "
            f"all registered params: {registered_params / 1e6:.4f} M"
        )

if __name__ == '__main__':
    main()
