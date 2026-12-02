from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from pycocotools.cocoeval import COCOeval


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from handoff_common import ensure_dir, resolve_path, setup_detector2d  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a 2ddet ctdet checkpoint on a carfusion_kpbox_ctdet-format val split.")
    parser.add_argument("--ann-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--keep-res", action="store_true")
    return parser.parse_args()


def summarize_bbox_eval(coco_eval: COCOeval) -> dict:
    stat_names = [
        "AP",
        "AP50",
        "AP75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "AR_max1",
        "AR_max10",
        "AR_max100",
        "AR_small",
        "AR_medium",
        "AR_large",
    ]
    metrics = {name: float(value) for name, value in zip(stat_names, coco_eval.stats.tolist())}

    precision = coco_eval.eval.get("precision")
    recall = coco_eval.eval.get("recall")
    area_index = 0
    max_det_index = len(coco_eval.params.maxDets) - 1
    class_index = 0
    per_iou = []
    if precision is not None and recall is not None:
        for idx, iou_thr in enumerate(coco_eval.params.iouThrs.tolist()):
            p = precision[idx, :, class_index, area_index, max_det_index]
            p = p[p > -1]
            ap = float(np.mean(p)) if p.size else None
            r = float(recall[idx, class_index, area_index, max_det_index]) if recall[idx, class_index, area_index, max_det_index] > -1 else None
            per_iou.append(
                {
                    "iou": round(float(iou_thr), 2),
                    "ap": ap,
                    "recall": r,
                }
            )
    metrics["per_iou"] = per_iou
    return metrics


def main():
    args = parse_args()
    ann_dir = resolve_path(args.ann_dir)
    image_root = resolve_path(args.image_root)
    checkpoint = resolve_path(args.checkpoint)
    output_dir = ensure_dir(args.output_dir)

    if not ann_dir.exists():
        raise FileNotFoundError(f"Annotation directory does not exist: {ann_dir}")
    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")

    opts_cls, detector_factory = setup_detector2d()
    from datasets.dataset_factory import dataset_factory  # noqa: E402

    opt_args = [
        "ctdet",
        "--dataset",
        "carfusion_kpbox_ctdet",
        "--carfusion_ann_dir",
        str(ann_dir),
        "--carfusion_hp_image_root",
        str(image_root),
        "--load_model",
        str(checkpoint),
        "--gpus",
        args.gpus,
        "--arch",
        args.arch,
        "--K",
        str(args.topk),
        "--save_dir_override",
        str(output_dir),
        "--not_prefetch_test",
    ]
    if args.keep_res:
        opt_args.append("--keep_res")
    opt = opts_cls().init(opt_args)

    dataset = dataset_factory[opt.dataset](opt, args.split)
    detector = detector_factory[opt.task](opt)

    results = {}
    time_stats = {key: [] for key in ("tot", "load", "pre", "net", "dec", "post", "merge")}
    start_time = time.time()
    for img_id in dataset.images:
        img_info = dataset.coco.loadImgs(ids=[img_id])[0]
        img_path = os.path.join(dataset.img_dir, img_info["file_name"])
        ret = detector.run(img_path)
        results[int(img_id)] = ret["results"]
        for key in time_stats:
            time_stats[key].append(float(ret.get(key, 0.0)))
    elapsed = time.time() - start_time

    dataset.save_results(results, str(output_dir))
    results_json = output_dir / "results.json"
    coco_dets = dataset.coco.loadRes(str(results_json))
    coco_eval = COCOeval(dataset.coco, coco_dets, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    metrics = summarize_bbox_eval(coco_eval)
    payload = {
        "ann_dir": str(ann_dir),
        "image_root": str(image_root),
        "checkpoint": str(checkpoint),
        "output_dir": str(output_dir),
        "split": args.split,
        "num_images": len(dataset.images),
        "elapsed_sec": elapsed,
        "avg_time": {
            key: (sum(values) / len(values) if values else 0.0)
            for key, values in time_stats.items()
        },
        "metrics": metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
