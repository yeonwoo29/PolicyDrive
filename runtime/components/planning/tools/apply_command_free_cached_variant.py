import argparse
import os
import sys

import mmcv
import numpy as np
import torch


TOOLS_DIR = os.path.dirname(__file__)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from sweep_command_free_cached_outputs import compute_metric, load_scorer, select_idx  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply a cached command-free 18-way selector variant to an outputs.pkl file."
    )
    parser.add_argument("--cache", required=True)
    parser.add_argument("--outputs", default=None, help="Defaults to cache['result_path'].")
    parser.add_argument("--out", required=True)
    parser.add_argument("--scorer", default=None)
    parser.add_argument("--cmdw", type=float, default=1.0)
    parser.add_argument("--x-abs", type=float, default=0.0)
    parser.add_argument("--y-end", type=float, default=0.0)
    parser.add_argument("--x-end", type=float, default=0.0)
    parser.add_argument("--residual", type=float, default=0.0)
    parser.add_argument("--shape-weight", type=float, default=1.0)
    parser.add_argument("--margin-threshold", type=float, default=None)
    parser.add_argument("--min-logit", type=float, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def convert_like(tensor, reference):
    if isinstance(reference, torch.Tensor):
        return tensor.to(dtype=reference.dtype, device=reference.device)
    if isinstance(reference, np.ndarray):
        return tensor.cpu().numpy().astype(reference.dtype, copy=False)
    return tensor.cpu().numpy()


def main():
    args = parse_args()
    cache = torch.load(args.cache, map_location="cpu")
    outputs_path = args.outputs or cache["result_path"]
    outputs = mmcv.load(outputs_path)

    variant = {
        "cmdw": args.cmdw,
        "x_abs": args.x_abs,
        "y_end": args.y_end,
        "x_end": args.x_end,
        "residual": args.residual,
        "shape_weight": args.shape_weight,
    }
    if args.margin_threshold is not None:
        variant["margin_threshold"] = args.margin_threshold
    if args.min_logit is not None:
        variant["min_logit"] = args.min_logit
    if args.scorer:
        variant["scorer"] = args.scorer
        scorer = load_scorer(args.scorer, args.device)
    else:
        scorer = None

    idx = select_idx(cache, variant, scorer=scorer, device=args.device)
    obj_box, l2, obj_col = compute_metric(cache, idx)
    valid_indices = cache["valid_indices"].long()
    trajs = cache["trajs"].reshape(cache["trajs"].shape[0], 18, 6, 2)

    for cache_i, result_i in enumerate(valid_indices.tolist()):
        res = outputs[result_i]["img_bbox"]
        selected = trajs[cache_i, int(idx[cache_i])].clone()
        res["final_planning"] = convert_like(selected, res.get("final_planning"))
        res["selected_command_free_idx"] = int(idx[cache_i])
        res["selected_command_free_cmd"] = int(idx[cache_i]) // 6
        res["selected_command_free_mode"] = int(idx[cache_i]) % 6

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    mmcv.dump(outputs, args.out)
    print(f"wrote {args.out}")
    print(f"cache_metric,obj_box_col_percent={obj_box:.6f},L2={l2:.6f},obj_col_percent={obj_col:.6f}")
    print(f"variant={variant}")


if __name__ == "__main__":
    main()
