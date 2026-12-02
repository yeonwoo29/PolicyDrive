import argparse
import copy
import importlib
import io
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
        description="Evaluate command-free output rescoring variants in one dataset pass."
    )
    parser.add_argument("config")
    parser.add_argument("outputs")
    parser.add_argument("--scorer", default=None)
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


def load_scorer(path):
    if path is None:
        return None
    checkpoint = torch.load(path, map_location="cpu")
    feature_version = checkpoint.get("feature_version")
    if feature_version not in ("shape_scorer_split_v1", "shape_scorer_v2"):
        raise ValueError(f"Unsupported scorer feature_version={feature_version}")
    input_dim = int(checkpoint.get("input_dim", checkpoint["mu"].numel()))
    hidden_dim = int(checkpoint.get("hidden_dim", 64))
    scorer_cls = ModeShapeScorerV2 if feature_version == "shape_scorer_v2" else ModeShapeScorer
    scorer = scorer_cls(input_dim=input_dim, hidden_dim=hidden_dim)
    scorer.load_state_dict(checkpoint["state_dict"])
    scorer.eval()
    for param in scorer.parameters():
        param.requires_grad_(False)
    return scorer, checkpoint["mu"].float(), checkpoint["sd"].float().clamp_min(1e-4)


def logit(score):
    score = score.clamp(1e-6, 1 - 1e-6)
    return torch.log(score / (1 - score))


def command_prob(res):
    for key in ("effective_command_prob", "policy_command_prob", "raw_policy_command_prob"):
        value = res.get(key)
        if value is not None:
            return value.float().clamp_min(1e-6)
    return torch.full((3,), 1.0 / 3.0)


def apply_bias(plan_cls, plan_reg, x_abs=0.0, y_end=0.0, min_logit=None):
    adjusted = plan_cls.float().clone()
    if min_logit is not None:
        adjusted = adjusted.clamp_min(float(min_logit))
    if x_abs:
        adjusted = adjusted + float(x_abs) * plan_reg[..., -1, 0].abs()
    if y_end:
        y = plan_reg[..., -1, 1]
        adjusted = adjusted + float(y_end) * (y - y.mean(dim=-1, keepdim=True))
    return adjusted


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


def shape_scores(plan_cls, plan_reg, scorer_bundle):
    scorer, mu, sd = scorer_bundle
    features = build_features(plan_cls.unsqueeze(0), plan_reg.unsqueeze(0))
    with torch.no_grad():
        return scorer((features - mu) / sd).squeeze(0)


def select_final(res, variant, scorer_bundle):
    plan = res["planning"].float()
    plan_reg = plan.reshape(3, 6, 6, 2)
    base_cls = logit(res["planning_score"].float()).reshape(3, 6)
    cmd_log = command_prob(res).log().unsqueeze(-1)
    adjusted = apply_bias(
        base_cls,
        plan_reg,
        x_abs=variant.get("x_abs", 0.0),
        y_end=variant.get("y_end", 0.0),
        min_logit=variant.get("min_logit"),
    )
    flat_score = (adjusted + float(variant.get("cmdw", 1.0)) * cmd_log).reshape(-1)
    flat_plan = plan_reg.reshape(18, 6, 2)
    if variant.get("shape", False):
        if scorer_bundle is None:
            raise RuntimeError("shape variant requires --scorer")
        shape_input = (adjusted + float(variant.get("cmdw", 1.0)) * cmd_log).reshape(18)
        shape_score = shape_scores(shape_input, flat_plan, scorer_bundle)
        residual = float(variant.get("residual", 0.0))
        weight = float(variant.get("weight", 1.0))
        final_score = residual * flat_score + weight * shape_score
    else:
        final_score = flat_score
    return flat_plan[int(final_score.argmax())].cpu()


def metric_avg(values):
    cum = []
    for i in range(len(values)):
        cum.append(values[: i + 1].mean())
    return float((cum[1] + cum[3] + cum[5]) / 3.0)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    scorer_bundle = load_scorer(args.scorer)
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu")
    outputs = mmcv.load(args.outputs)

    variants = [
        ("evalfix2_final", None),
        ("shape_xabs0_y0", dict(shape=True)),
        ("shape_xabs0p5_y01", dict(shape=True, x_abs=-0.5, y_end=0.1)),
        ("shape_xabs1_y01", dict(shape=True, x_abs=-1.0, y_end=0.1)),
        ("shape_xabs1_y025", dict(shape=True, x_abs=-1.0, y_end=0.25)),
        ("shape_xabs2_y01", dict(shape=True, x_abs=-2.0, y_end=0.1)),
        ("shape_xabs2_y025", dict(shape=True, x_abs=-2.0, y_end=0.25)),
        ("bias_xabs1_y01", dict(x_abs=-1.0, y_end=0.1)),
        ("bias_xabs2_y01", dict(x_abs=-2.0, y_end=0.1)),
        ("bias_xabs1_y025", dict(x_abs=-1.0, y_end=0.25)),
    ]

    final_plans = {name: [] for name, _ in variants}
    for item in tqdm(outputs, desc="select"):
        res = item["img_bbox"]
        for name, variant in variants:
            if variant is None:
                final_plans[name].append(res["final_planning"].float().cpu())
            else:
                final_plans[name].append(select_final(res, variant, scorer_bundle))

    from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric

    dataset = build_dataset(cfg.data.test.eval_config)
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=min(4, max(1, os.cpu_count() or 1)),
        shuffle=False,
        dist=False,
    )
    metrics = {name: PlanningMetric() for name, _ in variants}
    for i, data in enumerate(tqdm(dataloader, desc="eval")):
        sdc_planning = data["gt_ego_fut_trajs"].cumsum(dim=-2).unsqueeze(1)
        sdc_mask = data["gt_ego_fut_masks"].unsqueeze(-1).repeat(1, 1, 2).unsqueeze(1)
        if not sdc_mask.all():
            continue
        fut_boxes = data["fut_boxes"]
        for name, metric in metrics.items():
            pred = final_plans[name][i].unsqueeze(0)
            metric.update(
                pred[:, :6, :2].clone(),
                sdc_planning[0, :, :6, :2].clone(),
                sdc_mask[0, :, :6, :2].clone(),
                fut_boxes,
            )

    print("name,obj_box_col_percent,L2,obj_col_percent")
    for name, metric in metrics.items():
        result = metric.compute()
        obj_box = metric_avg(result["obj_box_col"]) * 100.0
        l2 = metric_avg(result["L2"])
        obj_col = metric_avg(result["obj_col"]) * 100.0
        print(f"{name},{obj_box:.6f},{l2:.6f},{obj_col:.6f}")


if __name__ == "__main__":
    main()
