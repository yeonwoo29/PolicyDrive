#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from nuscenes import NuScenes
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.loaders import load_gt as original_load_gt
from nuscenes.eval.detection.config import config_factory
from nuscenes.eval.detection.evaluate import DetectionEval
import nuscenes.eval.detection.evaluate as detection_evaluate_module


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a subset of nuScenes predictions by filtering GT to result tokens.")
    parser.add_argument("--result-path", type=Path, required=True, help="Path to results_nusc.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write metrics_summary.json")
    parser.add_argument("--data-root", type=Path, default=Path("/data/nuscene"))
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--eval-set", type=str, default="val")
    parser.add_argument("--config-name", type=str, default="detection_cvpr_2019")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    with args.result_path.open("r", encoding="utf-8") as handle:
        result_payload = json.load(handle)
    sample_tokens = set(result_payload.get("results", {}).keys())
    if not sample_tokens:
        raise ValueError(f"No prediction sample tokens found in {args.result_path}")

    def filtered_load_gt(nusc, eval_set, box_cls, verbose=False):
        gt_boxes = original_load_gt(nusc, eval_set, box_cls, verbose=verbose)
        filtered = EvalBoxes()
        for sample_token in gt_boxes.sample_tokens:
            if sample_token in sample_tokens:
                filtered.add_boxes(sample_token, gt_boxes[sample_token])
        return filtered

    detection_evaluate_module.load_gt = filtered_load_gt

    nusc = NuScenes(version=args.version, dataroot=str(args.data_root), verbose=args.verbose)
    config = config_factory(args.config_name)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    evaluator = DetectionEval(
        nusc=nusc,
        config=config,
        result_path=str(args.result_path),
        eval_set=args.eval_set,
        output_dir=str(args.output_dir),
        verbose=args.verbose,
    )
    summary = evaluator.main(plot_examples=0, render_curves=False)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
