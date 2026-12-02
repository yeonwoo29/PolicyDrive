from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from handoff_common import REPO_ROOT, resolve_path, run_detector2d_command


def parse_args():
    parser = argparse.ArgumentParser(description="Train the stage-2 CarFusion crop keypoint model.")
    parser.add_argument("--image-root", type=Path, required=True, help="Root directory of generated crop images.")
    parser.add_argument("--ann-dir", type=Path, required=True, help="Directory containing carfusion_kpbox_crop_hp_[train|val].json.")
    parser.add_argument("--save-dir", type=Path, default=REPO_ROOT / "outputs" / "carfusion_kpbox_crop_hp", help="Directory for model checkpoints.")
    parser.add_argument("--load-model", type=Path, default=None, help="Checkpoint to initialize from.")
    parser.add_argument("--resume", action="store_true", help="Resume from <save-dir>/model_last.pth.")
    parser.add_argument("--gpus", default="0", help="CUDA device string. Use -1 for CPU.")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--input-res", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--master-batch-size", type=int, default=None)
    parser.add_argument("--num-epochs", type=int, default=25)
    parser.add_argument("--num-iters", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.25e-4)
    parser.add_argument("--lr-step", default="15,20")
    parser.add_argument("--val-intervals", type=int, default=1)
    parser.add_argument("--print-iter", type=int, default=50)
    parser.add_argument("--print-images", type=int, default=-1)
    parser.add_argument("--flip", type=float, default=0.5)
    parser.add_argument("--early-stop-patience", type=int, default=-1)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--use-tqdm", action="store_true")
    parser.add_argument("--save-all", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    image_root = resolve_path(args.image_root)
    ann_dir = resolve_path(args.ann_dir)
    save_dir = resolve_path(args.save_dir)
    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"Annotation directory does not exist: {ann_dir}")
    save_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, str(REPO_ROOT / "check_dcn_backend.py")], cwd=str(REPO_ROOT), check=True)

    if args.resume:
        load_model = save_dir / "model_last.pth"
        if not load_model.exists():
            raise FileNotFoundError(f"--resume requested but {load_model} does not exist.")
        resume_args = ["--load_model", str(load_model), "--resume"]
    elif args.load_model is not None:
        load_model = resolve_path(args.load_model)
        if not load_model.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {load_model}")
        resume_args = ["--load_model", str(load_model)]
    else:
        resume_args = []

    master_batch_size = args.master_batch_size if args.master_batch_size is not None else args.batch_size

    command = [
        "multi_pose",
        "--dataset",
        "carfusion_kpbox_crop_hp",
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
        "--input_res",
        str(args.input_res),
        "--batch_size",
        str(args.batch_size),
        "--master_batch_size",
        str(master_batch_size),
        "--num_epochs",
        str(args.num_epochs),
        "--num_iters",
        str(args.num_iters),
        "--lr",
        str(args.lr),
        "--lr_step",
        args.lr_step,
        "--gpus",
        args.gpus,
        "--num_workers",
        str(args.num_workers),
        "--val_intervals",
        str(args.val_intervals),
        "--print_iter",
        str(args.print_iter),
        "--print_images",
        str(args.print_images),
        "--early_stop_patience",
        str(args.early_stop_patience),
        "--early_stop_min_delta",
        str(args.early_stop_min_delta),
        "--keep_res",
        "--hm_hp_weight",
        "1",
        "--off_weight",
        "1",
        "--wh_weight",
        "0.1",
        "--flip",
        str(args.flip),
        *resume_args,
    ]
    if args.use_tqdm:
        command.append("--use_tqdm")
    if args.save_all:
        command.append("--save_all")
    run_detector2d_command("main.py", command)


if __name__ == "__main__":
    main()
