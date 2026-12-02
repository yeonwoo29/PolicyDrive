#!/usr/bin/env python3
"""Visualize depth predictions from baseline Perception and keypoint-aux Perception."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mmcv
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.runner import load_checkpoint

from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

try:
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg


CAM_NAMES = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", default="configs/perception/perception-r50-nuimage-cbgs.py")
    parser.add_argument("--baseline-checkpoint", default="work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth")
    parser.add_argument("--kp-config", default="configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py")
    parser.add_argument(
        "--kp-checkpoint",
        default=(
            "work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500/"
            "shard_095/epoch_1_ema.pth"
        ),
    )
    parser.add_argument(
        "--ann-file",
        default=(
            "work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500/"
            "shards/val_subset_13.pkl"
        ),
    )
    parser.add_argument(
        "--aux-cache-root",
        default="work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500/aux_cache",
    )
    parser.add_argument("--aux-score-thresh", type=float, default=0.10)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--auto-nonempty", action="store_true", help="Use the first sample with at least one aux token.")
    parser.add_argument("--search-limit", type=int, default=100)
    parser.add_argument("--out-dir", default="work_dirs/depth_compare_kpaux")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def enable_safe_inverse_fallback() -> None:
    original_torch_inverse = torch.inverse
    original_tensor_inverse = torch.Tensor.inverse

    def safe_torch_inverse(input_tensor, *args, **kwargs):
        if input_tensor.is_cuda:
            return original_torch_inverse(input_tensor.cpu(), *args, **kwargs).to(input_tensor.device)
        try:
            return original_torch_inverse(input_tensor, *args, **kwargs)
        except RuntimeError as err:
            if "CUSOLVER_STATUS_INTERNAL_ERROR" not in str(err):
                raise
            return original_torch_inverse(input_tensor.cpu(), *args, **kwargs).to(input_tensor.device)

    def safe_tensor_inverse(input_tensor):
        if input_tensor.is_cuda:
            return original_tensor_inverse(input_tensor.cpu()).to(input_tensor.device)
        try:
            return original_tensor_inverse(input_tensor)
        except RuntimeError as err:
            if "CUSOLVER_STATUS_INTERNAL_ERROR" not in str(err):
                raise
            return original_tensor_inverse(input_tensor.cpu()).to(input_tensor.device)

    torch.inverse = safe_torch_inverse
    torch.Tensor.inverse = safe_tensor_inverse


def load_cfg(path: str) -> Config:
    cfg = Config.fromfile(path)
    cfg = compat_cfg(cfg)
    cfg.model.pretrained = None
    return cfg


def configure_kp_dataset(cfg: Config, ann_file: str, aux_cache_root: str, aux_score_thresh: float) -> Config:
    cfg = cfg.copy()
    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = ann_file
    first = cfg.data.test.pipeline[0]
    first.aux_cache_root = aux_cache_root
    first.aux_score_thresh = aux_score_thresh
    return cfg


def unwrap_single_aug(value):
    if hasattr(value, "data"):
        value = value.data
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
        if hasattr(value, "data"):
            value = value.data
    return value


def batch_img_inputs(img_inputs):
    batched = []
    for item in img_inputs:
        if torch.is_tensor(item):
            batched.append(item.unsqueeze(0))
        else:
            batched.append(item)
    return tuple(batched)


def count_aux_tokens(img_inputs) -> int:
    if len(img_inputs) < 10 or not torch.is_tensor(img_inputs[9]):
        return 0
    return int(img_inputs[9].sum().item())


def to_device(value, device: torch.device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, tuple):
        return tuple(to_device(v, device) for v in value)
    if isinstance(value, list):
        return [to_device(v, device) for v in value]
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    return value


def build_and_run_depth(cfg: Config, checkpoint: str, img_inputs_cpu, device: torch.device):
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, checkpoint, map_location="cpu")
    model.to(device)
    model.eval()
    img_inputs = to_device(img_inputs_cpu, device)
    with torch.no_grad():
        _, _, img_preds_list = model.extract_feat(points=None, img=img_inputs, img_metas=None)
        depth_logits = img_preds_list[0]["depths"][-1].detach().float().cpu()
        fg_logits = img_preds_list[0]["fgs"][-1].detach().float().cpu()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return depth_logits, fg_logits


def expected_depth(depth_logits: torch.Tensor, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    prob = depth_logits.softmax(dim=1)
    depth_cfg = cfg.model.img_view_transformer.grid_config["depth"]
    depth_values = depth_logits.new_tensor(depth_cfg[0] + depth_cfg[2] * np.arange(depth_logits.shape[1]))
    expected = (prob * depth_values.view(1, -1, 1, 1)).sum(dim=1)
    confidence = prob.max(dim=1).values
    return expected.numpy(), confidence.numpy()


def extract_aux_heatmap(img_inputs_cpu, num_cams: int, target_hw: tuple[int, int]) -> np.ndarray:
    if len(img_inputs_cpu) < 8 or not torch.is_tensor(img_inputs_cpu[7]):
        return np.zeros((num_cams, *target_hw), dtype=np.float32)
    aux = img_inputs_cpu[7]
    # Shape after batching: B x (N * T) x 1 x H x W.
    if aux.dim() != 5:
        return np.zeros((num_cams, *target_hw), dtype=np.float32)
    total_views = aux.shape[1]
    num_frame = max(total_views // num_cams, 1)
    aux = aux.view(1, num_cams, num_frame, *aux.shape[2:])[:, :, 0]
    aux = F.interpolate(aux.reshape(num_cams, 1, aux.shape[-2], aux.shape[-1]), size=target_hw, mode="bilinear")
    return aux[:, 0].float().numpy()


def save_visualization(
    out_dir: Path,
    sample_index: int,
    baseline_depth: np.ndarray,
    kp_depth: np.ndarray,
    baseline_conf: np.ndarray,
    kp_conf: np.ndarray,
    aux_heatmap: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    num_cams = min(len(CAM_NAMES), baseline_depth.shape[0], kp_depth.shape[0])
    diff = kp_depth[:num_cams] - baseline_depth[:num_cams]
    abs_diff = np.abs(diff)

    depth_stack = np.concatenate([baseline_depth[:num_cams], kp_depth[:num_cams]], axis=0)
    vmin, vmax = np.percentile(depth_stack, [2, 98])
    diff_max = float(np.percentile(abs_diff, 98))
    diff_max = max(diff_max, 1e-3)

    fig, axes = plt.subplots(num_cams, 4, figsize=(18, 3.2 * num_cams), constrained_layout=True)
    if num_cams == 1:
        axes = axes[None, :]
    for cam_idx in range(num_cams):
        panels = (
            (baseline_depth[cam_idx], "baseline expected depth", "viridis", vmin, vmax),
            (kp_depth[cam_idx], "keypoint expected depth", "viridis", vmin, vmax),
            (diff[cam_idx], "keypoint - baseline", "coolwarm", -diff_max, diff_max),
            (aux_heatmap[cam_idx], "keypoint heatmap", "magma", 0.0, max(float(aux_heatmap.max()), 1e-3)),
        )
        for col_idx, (image, title, cmap, lo, hi) in enumerate(panels):
            ax = axes[cam_idx, col_idx]
            im = ax.imshow(image, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(f"{CAM_NAMES[cam_idx]}\n{title}", fontsize=9)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01)

    fig_path = out_dir / f"sample_{sample_index:04d}_depth_compare_allcams.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    np.savez_compressed(
        out_dir / f"sample_{sample_index:04d}_depth_compare_arrays.npz",
        baseline_expected_depth=baseline_depth[:num_cams],
        keypoint_expected_depth=kp_depth[:num_cams],
        depth_diff=diff,
        baseline_confidence=baseline_conf[:num_cams],
        keypoint_confidence=kp_conf[:num_cams],
        aux_heatmap=aux_heatmap[:num_cams],
        camera_names=np.asarray(CAM_NAMES[:num_cams]),
    )

    for cam_idx in range(num_cams):
        fig, axes = plt.subplots(1, 4, figsize=(18, 4), constrained_layout=True)
        for ax, (image, title, cmap, lo, hi) in zip(
            axes,
            (
                (baseline_depth[cam_idx], "baseline expected depth", "viridis", vmin, vmax),
                (kp_depth[cam_idx], "keypoint expected depth", "viridis", vmin, vmax),
                (diff[cam_idx], "keypoint - baseline", "coolwarm", -diff_max, diff_max),
                (aux_heatmap[cam_idx], "keypoint heatmap", "magma", 0.0, max(float(aux_heatmap.max()), 1e-3)),
            ),
        ):
            im = ax.imshow(image, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(title)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01)
        fig.suptitle(CAM_NAMES[cam_idx])
        fig.savefig(out_dir / f"sample_{sample_index:04d}_{CAM_NAMES[cam_idx]}_depth_compare.png", dpi=160)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    enable_safe_inverse_fallback()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / args.out_dir
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    baseline_cfg = load_cfg(args.baseline_config)
    kp_cfg = configure_kp_dataset(load_cfg(args.kp_config), args.ann_file, args.aux_cache_root, args.aux_score_thresh)

    dataset = build_dataset(kp_cfg.data.test)
    sample_index = args.sample_index
    sample = dataset[sample_index]
    img_inputs = unwrap_single_aug(sample["img_inputs"])
    if args.auto_nonempty:
        limit = min(len(dataset), args.search_limit)
        for idx in range(limit):
            candidate = dataset[idx]
            candidate_img_inputs = unwrap_single_aug(candidate["img_inputs"])
            if count_aux_tokens(candidate_img_inputs) > 0:
                sample_index = idx
                sample = candidate
                img_inputs = candidate_img_inputs
                break
    img_inputs = batch_img_inputs(img_inputs)

    baseline_logits, _ = build_and_run_depth(baseline_cfg, args.baseline_checkpoint, img_inputs, device)
    kp_logits, _ = build_and_run_depth(kp_cfg, args.kp_checkpoint, img_inputs, device)

    baseline_depth, baseline_conf = expected_depth(baseline_logits, baseline_cfg)
    kp_depth, kp_conf = expected_depth(kp_logits, kp_cfg)
    aux_heatmap = extract_aux_heatmap(img_inputs, len(CAM_NAMES), baseline_depth.shape[-2:])

    save_visualization(out_dir, sample_index, baseline_depth, kp_depth, baseline_conf, kp_conf, aux_heatmap)

    diff = kp_depth[: len(CAM_NAMES)] - baseline_depth[: len(CAM_NAMES)]
    summary = {
        "sample_index": sample_index,
        "aux_token_count": count_aux_tokens(img_inputs),
        "device": str(device),
        "baseline_checkpoint": args.baseline_checkpoint,
        "kp_checkpoint": args.kp_checkpoint,
        "mean_abs_depth_diff": float(np.mean(np.abs(diff))),
        "p95_abs_depth_diff": float(np.percentile(np.abs(diff), 95)),
        "max_abs_depth_diff": float(np.max(np.abs(diff))),
        "output_dir": str(out_dir),
    }
    mmcv.dump(summary, out_dir / f"sample_{sample_index:04d}_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
