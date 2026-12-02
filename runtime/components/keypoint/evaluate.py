from __future__ import annotations

import argparse
from pathlib import Path

from handoff_common import DEFAULT_ANN_DIR, DEFAULT_WEIGHTS_DIR, REPO_ROOT, resolve_path, run_detector2d_command


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the crop-based vehicle keypoint model on the val split.")
    parser.add_argument("--image-root", type=Path, required=True, help="Root directory of cropped vehicle images.")
    parser.add_argument("--ann-dir", type=Path, default=DEFAULT_ANN_DIR, help="Directory containing crop train/val COCO annotations.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS_DIR / "model_best.pth", help="Checkpoint to evaluate.")
    parser.add_argument("--save-dir", type=Path, default=REPO_ROOT / "outputs" / "eval", help="Directory for results.json.")
    parser.add_argument("--gpus", default="0", help="CUDA device string. Use -1 for CPU.")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--topk", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    image_root = resolve_path(args.image_root)
    ann_dir = resolve_path(args.ann_dir)
    checkpoint = resolve_path(args.checkpoint)
    save_dir = resolve_path(args.save_dir)
    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"Annotation directory does not exist: {ann_dir}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    save_dir.mkdir(parents=True, exist_ok=True)

    command = [
        "multi_pose",
        "--dataset",
        "carfusion_crop_hp",
        "--carfusion_ann_dir",
        str(ann_dir),
        "--carfusion_crop_hp_image_root",
        str(image_root),
        "--exp_id",
        save_dir.name,
        "--save_dir_override",
        str(save_dir),
        "--arch",
        args.arch,
        "--load_model",
        str(checkpoint),
        "--gpus",
        args.gpus,
        "--keep_res",
        "--not_prefetch_test",
        "--K",
        str(args.topk),
    ]
    run_detector2d_command("test.py", command)


if __name__ == "__main__":
    main()
