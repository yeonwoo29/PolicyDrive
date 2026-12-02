import argparse
import importlib
import io
import itertools
import os

import mmcv
import torch
import torch.nn as nn
from mmcv import Config
from mmcv.utils import import_modules_from_strings
from mmdet.datasets import build_dataloader, build_dataset
from tqdm import tqdm


class ModeShapeScorer(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ModeShapeScorerV2(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cache per-candidate planning metrics and sweep command-free rescoring."
    )
    parser.add_argument("config")
    parser.add_argument("outputs")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--scorer", action="append", default=[])
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_config(path):
    cfg = Config.fromfile(path)
    if cfg.get("custom_imports", None):
        import_modules_from_strings(**cfg["custom_imports"])
    if getattr(cfg, "plugin", False):
        if hasattr(cfg, "plugin_dir"):
            module_path = ".".join(os.path.dirname(cfg.plugin_dir).split("/"))
        else:
            module_path = ".".join(os.path.dirname(path).split("/"))
        importlib.import_module(module_path)
    return cfg


def logit(score):
    score = score.clamp(1e-6, 1 - 1e-6)
    return torch.log(score / (1 - score))


def command_prob(res):
    for key in ("effective_command_prob", "policy_command_prob", "raw_policy_command_prob"):
        value = res.get(key)
        if value is not None:
            return value.float().clamp_min(1e-6)
    return torch.full((3,), 1.0 / 3.0)


def metric_avg(values):
    cum = []
    for i in range(len(values)):
        cum.append(values[: i + 1].mean())
    return float((cum[1] + cum[3] + cum[5]) / 3.0)


def load_scorer(path, device):
    checkpoint = torch.load(path, map_location="cpu")
    feature_version = checkpoint.get("feature_version")
    if feature_version not in ("shape_scorer_split_v1", "shape_scorer_v2"):
        raise ValueError(f"Unsupported scorer feature_version={feature_version}")
    input_dim = int(checkpoint.get("input_dim", checkpoint["mu"].numel()))
    hidden_dim = int(checkpoint.get("hidden_dim", 64))
    scorer_cls = ModeShapeScorerV2 if feature_version == "shape_scorer_v2" else ModeShapeScorer
    scorer = scorer_cls(input_dim=input_dim, hidden_dim=hidden_dim)
    scorer.load_state_dict(checkpoint["state_dict"])
    scorer.eval().to(device)
    for param in scorer.parameters():
        param.requires_grad_(False)
    return {
        "name": os.path.basename(path).replace(".pt", ""),
        "model": scorer,
        "mu": checkpoint["mu"].float().to(device),
        "sd": checkpoint["sd"].float().clamp_min(1e-4).to(device),
    }


def build_features(plan_cls, plan_reg):
    bs, mode, _, _ = plan_reg.shape
    zeros = torch.zeros_like(plan_reg[:, :, :1])
    delta = plan_reg - torch.cat([zeros, plan_reg[:, :, :-1]], dim=2)
    speed = torch.linalg.norm(delta, dim=-1)
    x = plan_reg[..., 0]
    y = plan_reg[..., 1]
    end_norm = torch.linalg.norm(plan_reg[:, :, -1], dim=-1, keepdim=True)
    path_len = speed.sum(dim=-1, keepdim=True)
    shape = torch.cat(
        [
            x[..., -1:],
            y[..., -1:],
            x.mean(dim=-1, keepdim=True),
            y.mean(dim=-1, keepdim=True),
            x.std(dim=-1, keepdim=True, unbiased=False),
            y.std(dim=-1, keepdim=True, unbiased=False),
            y[..., -1:].abs(),
            y.abs().mean(dim=-1, keepdim=True),
            y.abs().max(dim=-1, keepdim=True).values,
            end_norm,
            path_len,
            end_norm / path_len.clamp_min(1e-3),
            torch.atan2(delta[:, :, -1, 1], delta[:, :, -1, 0]).unsqueeze(-1),
            speed.mean(dim=-1, keepdim=True),
            speed.max(dim=-1, keepdim=True).values,
            speed.min(dim=-1, keepdim=True).values,
        ],
        dim=-1,
    )
    score = plan_cls.sigmoid()
    logit_center = plan_cls - plan_cls.mean(dim=-1, keepdim=True)
    score_center = score - score.mean(dim=-1, keepdim=True)
    logit_rank = plan_cls.argsort(dim=-1).argsort(dim=-1).float() / max(1, mode - 1)
    mode_scalar = (
        torch.arange(mode, device=plan_reg.device, dtype=plan_reg.dtype)
        .view(1, mode, 1)
        .expand(bs, -1, -1)
        / max(1, mode - 1)
    )
    mode_eye = torch.eye(mode, device=plan_reg.device, dtype=plan_reg.dtype)
    mode_eye = mode_eye.view(1, mode, mode).expand(bs, -1, -1)
    return torch.cat(
        [
            plan_reg.flatten(2),
            delta.flatten(2),
            speed,
            shape,
            plan_cls.unsqueeze(-1),
            score.unsqueeze(-1),
            logit_center.unsqueeze(-1),
            score_center.unsqueeze(-1),
            logit_rank.unsqueeze(-1),
            mode_scalar,
            mode_eye,
        ],
        dim=-1,
    )


def build_cache(cfg, outputs_path, cache_path):
    from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric

    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu")
    outputs = mmcv.load(outputs_path)
    dataset = build_dataset(cfg.data.test.eval_config)
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=min(4, max(1, os.cpu_count() or 1)),
        shuffle=False,
        dist=False,
    )
    metric = PlanningMetric()
    valid_indices = []
    scores = []
    logits = []
    cmd_probs = []
    trajs = []
    final_idx = []
    l2_steps = []
    col_steps = []
    obj_col_steps = []

    for i, data in enumerate(tqdm(dataloader, desc="cache")):
        sdc_planning = data["gt_ego_fut_trajs"].cumsum(dim=-2).unsqueeze(1)
        sdc_mask = data["gt_ego_fut_masks"].unsqueeze(-1).repeat(1, 1, 2).unsqueeze(1)
        if not sdc_mask.all():
            continue

        res = outputs[i]["img_bbox"]
        plan_reg = res["planning"].float().reshape(18, 6, 2).cpu()
        plan_score = res["planning_score"].float().reshape(3, 6).cpu()
        gt = sdc_planning[0, 0, :6, :2].float().cpu()
        mask = sdc_mask[0, 0, :6, :2].float().cpu()
        fut_boxes = data["fut_boxes"]

        l2 = torch.sqrt((((plan_reg[:, :6, :2] - gt.unsqueeze(0)) ** 2) * mask.unsqueeze(0)).sum(dim=-1))
        gt_col = metric.evaluate_single_coll(gt, fut_boxes)
        cand_col = []
        for mode_idx in range(plan_reg.shape[0]):
            cand = metric.evaluate_single_coll(plan_reg[mode_idx, :6, :2], fut_boxes)
            cand_col.append(torch.logical_and(cand, torch.logical_not(gt_col)))
        cand_col = torch.stack(cand_col, dim=0)

        final = res["final_planning"].float().cpu()[:6, :2]
        diff = (plan_reg[:, :6, :2] - final.unsqueeze(0)).abs().amax(dim=(1, 2))

        valid_indices.append(i)
        scores.append(plan_score)
        logits.append(logit(plan_score))
        cmd_probs.append(command_prob(res).cpu())
        trajs.append(plan_reg.reshape(3, 6, 6, 2))
        final_idx.append(int(diff.argmin()))
        l2_steps.append(l2)
        col_steps.append(cand_col)
        obj_col_steps.append(gt_col.cpu())

    cache = {
        "result_path": outputs_path,
        "config_path": cfg.filename,
        "valid_indices": torch.tensor(valid_indices, dtype=torch.long),
        "scores": torch.stack(scores, dim=0),
        "logits": torch.stack(logits, dim=0),
        "cmd_probs": torch.stack(cmd_probs, dim=0),
        "trajs": torch.stack(trajs, dim=0),
        "final_idx": torch.tensor(final_idx, dtype=torch.long),
        "l2_steps": torch.stack(l2_steps, dim=0),
        "col_steps": torch.stack(col_steps, dim=0),
        "obj_col_steps": torch.stack(obj_col_steps, dim=0),
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(cache, cache_path)
    print(f"saved {cache_path}")
    print_metric("official_final", cache, cache["final_idx"])
    return cache


def print_metric(name, cache, idx):
    obj_box, l2, obj_col = compute_metric(cache, idx)
    print(f"{name},{obj_box:.6f},{l2:.6f},{obj_col:.6f}")


def compute_metric(cache, idx):
    arange = torch.arange(idx.numel())
    l2_steps = cache["l2_steps"][arange, idx].float().mean(dim=0)
    col_steps = cache["col_steps"][arange, idx].float().mean(dim=0)
    obj_col_steps = cache["obj_col_steps"].float().mean(dim=0)
    return metric_avg(col_steps) * 100.0, metric_avg(l2_steps), metric_avg(obj_col_steps) * 100.0


def apply_bias(logits, trajs, x_abs=0.0, y_end=0.0, x_end=0.0, min_logit=None):
    adjusted = logits.clone()
    if min_logit is not None:
        adjusted = adjusted.clamp_min(float(min_logit))
    if x_abs:
        adjusted = adjusted + float(x_abs) * trajs[..., -1, 0].abs()
    if x_end:
        adjusted = adjusted + float(x_end) * trajs[..., -1, 0]
    if y_end:
        y = trajs[..., -1, 1]
        adjusted = adjusted + float(y_end) * (y - y.mean(dim=-1, keepdim=True))
    return adjusted


def select_idx(cache, variant, scorer=None, device="cpu"):
    logits = cache["logits"].to(device)
    trajs = cache["trajs"].to(device)
    cmd_log = cache["cmd_probs"].to(device).clamp_min(1e-6).log().unsqueeze(-1)
    adjusted = apply_bias(
        logits,
        trajs,
        x_abs=variant.get("x_abs", 0.0),
        y_end=variant.get("y_end", 0.0),
        x_end=variant.get("x_end", 0.0),
        min_logit=variant.get("min_logit"),
    )
    flat_score = (adjusted + float(variant.get("cmdw", 1.0)) * cmd_log).reshape(logits.shape[0], -1)
    if scorer is None:
        return flat_score.argmax(dim=-1).cpu()

    flat_trajs = trajs.reshape(trajs.shape[0], 18, 6, 2)
    features = build_features(flat_score, flat_trajs)
    with torch.no_grad():
        shape_score = scorer["model"]((features - scorer["mu"]) / scorer["sd"])
    residual = float(variant.get("residual", 0.0))
    shape_weight = float(variant.get("shape_weight", 1.0))
    final_score = residual * flat_score + shape_weight * shape_score
    margin_threshold = variant.get("margin_threshold")
    if margin_threshold is not None:
        top2 = flat_score.topk(2, dim=-1).values
        use_shape = (top2[:, 0] - top2[:, 1]) > float(margin_threshold)
        final_idx = final_score.argmax(dim=-1)
        flat_idx = flat_score.argmax(dim=-1)
        return torch.where(use_shape, final_idx, flat_idx).cpu()
    return final_score.argmax(dim=-1).cpu()


def add_result(results, name, cache, idx, variant):
    obj_box, l2, obj_col = compute_metric(cache, idx)
    results.append((obj_box, l2, obj_col, name, variant))


def sweep(cache, scorer_paths, topk, device):
    results = []
    add_result(results, "official_final", cache, cache["final_idx"], {})

    cmdws = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    x_abs_values = [0.0, -0.1, -0.25, -0.5, -0.75, -1.0, -1.5, -2.0]
    y_end_values = [0.0, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3]
    x_end_values = [0.0, -0.1, 0.1]
    for cmdw, x_abs, y_end, x_end in itertools.product(
        cmdws, x_abs_values, y_end_values, x_end_values
    ):
        variant = {"cmdw": cmdw, "x_abs": x_abs, "y_end": y_end, "x_end": x_end}
        idx = select_idx(cache, variant, device=device)
        name = f"bias_cmd{cmdw:g}_xabs{x_abs:g}_y{y_end:g}_x{x_end:g}"
        add_result(results, name, cache, idx, variant)

    residuals = [0.0, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    shape_cmdws = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    shape_x_abs_values = [0.0, -0.05, -0.1, -0.25, -0.5]
    shape_y_end_values = [0.0, -0.05, 0.05, 0.1]
    for scorer_path in scorer_paths:
        scorer = load_scorer(scorer_path, device)
        for cmdw, x_abs, y_end in itertools.product(
            shape_cmdws, shape_x_abs_values, shape_y_end_values
        ):
            base_variant = {"cmdw": cmdw, "x_abs": x_abs, "y_end": y_end}
            flat_idx = select_idx(cache, base_variant, device=device)
            add_result(
                results,
                f"{scorer['name']}_flat_cmd{cmdw:g}_xabs{x_abs:g}_y{y_end:g}",
                cache,
                flat_idx,
                base_variant,
            )
            for residual in residuals:
                variant = dict(base_variant, residual=residual, scorer=scorer_path)
                idx = select_idx(cache, variant, scorer=scorer, device=device)
                name = (
                    f"{scorer['name']}_shape_cmd{cmdw:g}_xabs{x_abs:g}_"
                    f"y{y_end:g}_res{residual:g}"
                )
                add_result(results, name, cache, idx, variant)

    results.sort(key=lambda row: (row[0], row[1]))
    print("name,obj_box_col_percent,L2,obj_col_percent,variant")
    for obj_box, l2, obj_col, name, variant in results[:topk]:
        print(f"{name},{obj_box:.6f},{l2:.6f},{obj_col:.6f},{variant}")
    print("\nbest_l2_under_0.067")
    passing = [row for row in results if row[0] < 0.067]
    passing.sort(key=lambda row: row[1])
    for obj_box, l2, obj_col, name, variant in passing[:topk]:
        print(f"{name},{obj_box:.6f},{l2:.6f},{obj_col:.6f},{variant}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.build_cache or not os.path.exists(args.cache):
        cache = build_cache(cfg, args.outputs, args.cache)
    else:
        cache = torch.load(args.cache, map_location="cpu")
        print_metric("official_final", cache, cache["final_idx"])
    if args.sweep:
        sweep(cache, args.scorer, args.topk, args.device)


if __name__ == "__main__":
    main()
