import argparse
import importlib
import io
import os

import mmcv
import torch
from mmcv import Config
from mmcv.utils import import_modules_from_strings
from mmdet.datasets import build_dataloader, build_dataset
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Build command-free 18-mode planning metric cache.")
    parser.add_argument("config")
    parser.add_argument("results")
    parser.add_argument("out")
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


def main():
    args = parse_args()
    cfg = load_config(args.config)

    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu")
    results = mmcv.load(args.results)

    from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric

    dataset = build_dataset(cfg.data.test.eval_config)
    num_workers = min(4, max(1, os.cpu_count() or 1))
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=num_workers,
        shuffle=False,
        dist=False,
    )
    metric = PlanningMetric()

    valid_indices = []
    gt_commands = []
    cmd_probs = []
    scores = []
    logits = []
    trajs = []
    final_idx = []
    l2_steps = []
    l2_metric = []
    col_steps = []

    step_denom = torch.arange(1, metric.n_future + 1).float()

    for i, data in enumerate(tqdm(dataloader)):
        sdc_planning = data["gt_ego_fut_trajs"].cumsum(dim=-2).unsqueeze(1)
        sdc_mask = data["gt_ego_fut_masks"].unsqueeze(-1).repeat(1, 1, 2).unsqueeze(1)
        if not sdc_mask.all():
            continue

        fut_boxes = data["fut_boxes"]
        res = results[i]["img_bbox"]
        plan = res["planning"].float()
        score = res["planning_score"].float()
        final = res["final_planning"].float()
        flat_plan = plan.reshape(18, *plan.shape[-2:])
        final_dist = ((flat_plan - final.unsqueeze(0)) ** 2).sum(dim=(1, 2))

        mode_l2 = []
        mode_col = []
        for mode in range(flat_plan.shape[0]):
            pred = flat_plan[mode].unsqueeze(0)
            l2 = metric.compute_L2(
                pred[:, :6, :2],
                sdc_planning[0, :, :6, :2],
                sdc_mask[0, :, :6, :2],
            )
            pred_for_col = pred[:, :6, :2].clone()
            gt_for_col = sdc_planning[0, :, :6, :2].clone()
            pred_for_col[..., 0] = -pred_for_col[..., 0]
            gt_for_col[..., 0] = -gt_for_col[..., 0]
            _, box_col = metric.evaluate_coll(pred_for_col, gt_for_col, fut_boxes)
            mode_l2.append(l2.squeeze(0).cpu())
            mode_col.append(box_col.bool().cpu())

        mode_l2 = torch.stack(mode_l2, dim=0)
        mode_col = torch.stack(mode_col, dim=0)
        cum_l2 = torch.cumsum(mode_l2, dim=1) / step_denom

        valid_indices.append(i)
        gt_commands.append(data["gt_ego_fut_cmd"].argmax(dim=-1).item())
        cmd_probs.append(command_prob(res).cpu())
        scores.append(score.cpu())
        logits.append(logit(score).cpu())
        trajs.append(plan.cpu())
        final_idx.append(int(final_dist.argmin()))
        l2_steps.append(mode_l2.cpu())
        l2_metric.append(cum_l2[:, [1, 3, 5]].mean(dim=1).cpu())
        col_steps.append(mode_col.cpu())

    cache = dict(
        result_path=args.results,
        config_path=args.config,
        valid_indices=torch.tensor(valid_indices, dtype=torch.long),
        gt_commands=torch.tensor(gt_commands, dtype=torch.long),
        cmd_probs=torch.stack(cmd_probs, dim=0),
        scores=torch.stack(scores, dim=0),
        logits=torch.stack(logits, dim=0),
        trajs=torch.stack(trajs, dim=0),
        final_idx=torch.tensor(final_idx, dtype=torch.long),
        l2_steps=torch.stack(l2_steps, dim=0),
        l2_metric=torch.stack(l2_metric, dim=0),
        col_steps=torch.stack(col_steps, dim=0),
    )
    mmcv.mkdir_or_exist(os.path.dirname(args.out))
    torch.save(cache, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
