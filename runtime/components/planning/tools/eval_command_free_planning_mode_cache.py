import argparse
import itertools

import torch


def planning_metric(cache, idx):
    ar = torch.arange(idx.numel())
    l2 = cache["l2_steps"][ar, idx].float().mean(dim=0)
    col = cache["col_steps"][ar, idx].float().mean(dim=0)
    denom = torch.arange(1, 7).float()
    l2_cum = torch.cumsum(l2, dim=0) / denom
    col_cum = torch.cumsum(col, dim=0) / denom
    return float(col_cum[[1, 3, 5]].mean() * 100), float(l2_cum[[1, 3, 5]].mean())


def print_metric(name, cache, idx):
    col, l2 = planning_metric(cache, idx)
    print(f"{name:36s} obj_box_col={col:.6f}% L2={l2:.6f}")


def col_metric(cache):
    col = cache["col_steps"].float()
    col_cum = torch.cumsum(col, dim=2) / torch.arange(1, 7).float()
    return col_cum[:, :, [1, 3, 5]].mean(dim=2)


def select(cache, cmdw=1.0, min_logit=None, x_abs=0.0, y_end=0.0):
    logits = cache["logits"].float().clone()
    trajs = cache["trajs"].float()
    if min_logit is not None:
        logits = logits.clamp_min(float(min_logit))
    if x_abs:
        logits = logits + float(x_abs) * trajs[..., -1, 0].abs()
    if y_end:
        y = trajs[..., -1, 1]
        logits = logits + float(y_end) * (y - y.mean(dim=-1, keepdim=True))
    score = logits + float(cmdw) * cache["cmd_probs"].float().clamp_min(1e-6).log().unsqueeze(-1)
    return score.reshape(score.shape[0], -1).argmax(dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache")
    parser.add_argument("--topk", type=int, default=30)
    args = parser.parse_args()

    cache = torch.load(args.cache, map_location="cpu")
    print(f"cache={args.cache} n={cache['valid_indices'].numel()}")
    print_metric("final_idx", cache, cache["final_idx"])
    print_metric("oracle_l2", cache, cache["l2_metric"].argmin(dim=1))
    cols = col_metric(cache)
    for penalty in (1, 5, 10, 25, 50, 100, 200, 500):
        idx = (cache["l2_metric"].float() + penalty * cols).argmin(dim=1)
        print_metric(f"oracle_pen{penalty}", cache, idx)

    candidates = []
    grid = itertools.product(
        (0.5, 0.75, 1.0, 1.25, 1.5),
        (None, -16.0, -14.0, -12.0, -10.0),
        (0.0, -0.5, -1.0, -2.0, -3.0, -4.0, -5.0),
        (0.0, 0.1, 0.25, 0.4, 0.6),
    )
    for cmdw, min_logit, x_abs, y_end in grid:
        idx = select(cache, cmdw=cmdw, min_logit=min_logit, x_abs=x_abs, y_end=y_end)
        col, l2 = planning_metric(cache, idx)
        candidates.append((col, l2, cmdw, min_logit, x_abs, y_end))

    print("\nlowest collision:")
    for col, l2, cmdw, min_logit, x_abs, y_end in sorted(
        candidates, key=lambda x: (x[0], x[1])
    )[: args.topk]:
        print(
            f"obj_box_col={col:.6f}% L2={l2:.6f} "
            f"cmdw={cmdw} min_logit={min_logit} x_abs={x_abs} y_end={y_end}"
        )

    print("\nbest passing collision by L2:")
    passing = [item for item in candidates if item[0] < 0.067]
    for col, l2, cmdw, min_logit, x_abs, y_end in sorted(passing, key=lambda x: (x[1], x[0]))[
        : args.topk
    ]:
        print(
            f"obj_box_col={col:.6f}% L2={l2:.6f} "
            f"cmdw={cmdw} min_logit={min_logit} x_abs={x_abs} y_end={y_end}"
        )


if __name__ == "__main__":
    main()
