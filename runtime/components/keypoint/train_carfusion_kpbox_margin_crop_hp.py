from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from handoff_common import DEFAULT_WEIGHTS_DIR, REPO_ROOT, resolve_path


DEFAULT_RAW_ROOT = Path(r"D:\data\carfusion")
DEFAULT_STAGE1_ANN_DIR = REPO_ROOT / "annotations" / "carfusion_kpbox"
DEFAULT_MARGIN_ANN_DIR = REPO_ROOT / "annotations" / "carfusion_kpbox_margin_crop_hp"
DEFAULT_CROP_IMAGE_ROOT = Path(r"D:\data\carfusion_kpbox_margin_crop_hp_crops") / "images"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare asymmetric-margin crop annotations from the existing kpbox bbox labels, "
            "then train the crop keypoint model one epoch at a time with 200-image visualization snapshots."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--stage1-ann-dir", type=Path, default=DEFAULT_STAGE1_ANN_DIR)
    parser.add_argument("--margin-ann-dir", type=Path, default=DEFAULT_MARGIN_ANN_DIR)
    parser.add_argument("--crop-image-root", type=Path, default=DEFAULT_CROP_IMAGE_ROOT)
    parser.add_argument("--pretrain", type=Path, default=DEFAULT_WEIGHTS_DIR / "model_best.pth")
    parser.add_argument("--save-dir", type=Path, default=REPO_ROOT / "outputs" / "carfusion_kpbox_margin_crop_hp")
    parser.add_argument("--viz-root", type=Path, default=REPO_ROOT / "outputs" / "carfusion_kpbox_margin_crop_hp_viz")
    parser.add_argument("--num-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--input-res", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.25e-4)
    parser.add_argument("--lr-step", default=None, help="Override LR step schedule. Defaults to 60% and 80% of total epochs.")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--left-margin", type=float, default=0.10)
    parser.add_argument("--right-margin", type=float, default=0.10)
    parser.add_argument("--top-margin", type=float, default=0.10)
    parser.add_argument("--bottom-margin", type=float, default=0.20)
    parser.add_argument("--vis-count", type=int, default=200)
    parser.add_argument("--score-thresh", type=float, default=0.1)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--overwrite-crops", action="store_true")
    parser.add_argument("--use-tqdm", action="store_true")
    return parser.parse_args()


def run_script(script_name: str, extra_args: list[str]) -> None:
    command = [sys.executable, str(REPO_ROOT / script_name), *extra_args]
    subprocess.run(command, cwd=str(REPO_ROOT), check=True)


def compute_lr_step(total_epochs: int) -> str:
    if total_epochs <= 2:
        return "1"
    candidates = sorted(
        {
            max(1, min(total_epochs - 1, int(round(total_epochs * 0.6)))),
            max(1, min(total_epochs - 1, int(round(total_epochs * 0.8)))),
        }
    )
    return ",".join(str(step) for step in candidates)


def load_last_epoch(save_dir: Path) -> int:
    state_path = save_dir / "training_state.json"
    if not state_path.exists():
        return 0
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return 0
    return int(payload.get("last_epoch", 0))


def checkpoint_for_epoch(save_dir: Path, epoch: int) -> Path:
    candidate = save_dir / f"model_{epoch}.pth"
    if candidate.exists():
        return candidate
    return save_dir / "model_last.pth"


def ensure_prepared(args) -> Path:
    margin_ann_dir = resolve_path(args.margin_ann_dir)
    crop_image_root = resolve_path(args.crop_image_root)
    required = [
        margin_ann_dir / "carfusion_kpbox_crop_hp_train.json",
        margin_ann_dir / "carfusion_kpbox_crop_hp_val.json",
        margin_ann_dir / "carfusion_kpbox_crop_hp_vis200.txt",
    ]
    if args.rebuild_data or any(not path.exists() for path in required) or not crop_image_root.exists():
        print("Preparing asymmetric-margin crop dataset...", flush=True)
        prepare_args = [
            "--raw-root",
            str(resolve_path(args.raw_root)),
            "--stage1-ann-dir",
            str(resolve_path(args.stage1_ann_dir)),
            "--output-ann-dir",
            str(margin_ann_dir),
            "--crop-image-root",
            str(crop_image_root),
            "--left-margin",
            str(args.left_margin),
            "--right-margin",
            str(args.right_margin),
            "--top-margin",
            str(args.top_margin),
            "--bottom-margin",
            str(args.bottom_margin),
            "--vis-count",
            str(args.vis_count),
        ]
        if args.overwrite_crops or args.rebuild_data:
            prepare_args.append("--overwrite-crops")
        run_script("prepare_carfusion_kpbox_margin_crop_hp.py", prepare_args)
    else:
        print("Using existing asymmetric-margin crop dataset.", flush=True)
    return margin_ann_dir / "carfusion_kpbox_crop_hp_vis200.txt"


def main():
    args = parse_args()
    raw_root = resolve_path(args.raw_root)
    stage1_ann_dir = resolve_path(args.stage1_ann_dir)
    margin_ann_dir = resolve_path(args.margin_ann_dir)
    crop_image_root = resolve_path(args.crop_image_root)
    pretrain = resolve_path(args.pretrain)
    save_dir = resolve_path(args.save_dir)
    viz_root = resolve_path(args.viz_root)
    viz_root.mkdir(parents=True, exist_ok=True)

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root does not exist: {raw_root}")
    if not stage1_ann_dir.exists():
        raise FileNotFoundError(f"Stage-1 annotation directory does not exist: {stage1_ann_dir}")
    if not pretrain.exists():
        raise FileNotFoundError(f"Pretrain checkpoint does not exist: {pretrain}")

    run_script("check_dcn_backend.py", [])
    vis_list = ensure_prepared(args)
    if args.prepare_only:
        return

    lr_step = args.lr_step if args.lr_step else compute_lr_step(args.num_epochs)
    print("Starting crop keypoint training for {} epochs.".format(args.num_epochs), flush=True)

    for target_epoch in range(1, args.num_epochs + 1):
        last_epoch = load_last_epoch(save_dir)
        if last_epoch < target_epoch:
            print("Training epoch {}/{}...".format(target_epoch, args.num_epochs), flush=True)
            train_args = [
                "--image-root",
                str(crop_image_root),
                "--ann-dir",
                str(margin_ann_dir),
                "--save-dir",
                str(save_dir),
                "--gpus",
                args.gpus,
                "--arch",
                args.arch,
                "--input-res",
                str(args.input_res),
                "--batch-size",
                str(args.batch_size),
                "--num-epochs",
                str(target_epoch),
                "--num-workers",
                str(args.num_workers),
                "--lr",
                str(args.lr),
                "--lr-step",
                lr_step,
                "--val-intervals",
                "1",
                "--print-iter",
                "50",
                "--save-all",
            ]
            if args.use_tqdm:
                train_args.append("--use-tqdm")
            if last_epoch > 0 and (save_dir / "model_last.pth").exists():
                train_args.append("--resume")
            else:
                train_args.extend(["--load-model", str(pretrain)])
            run_script("train_carfusion_kpbox_crop_hp.py", train_args)

        checkpoint = checkpoint_for_epoch(save_dir, target_epoch)
        epoch_output_dir = viz_root / f"epoch_{target_epoch:03d}"
        if (epoch_output_dir / "summary.json").exists():
            print("Visualization for epoch {} already exists.".format(target_epoch), flush=True)
            continue
        print("Rendering 200 crop visualizations for epoch {}...".format(target_epoch), flush=True)
        run_script(
            "infer_crops.py",
            [
                "--image-root",
                str(crop_image_root),
                "--image-list",
                str(vis_list),
                "--checkpoint",
                str(checkpoint),
                "--output-dir",
                str(epoch_output_dir),
                "--dataset",
                "carfusion_kpbox_crop_hp",
                "--score-thresh",
                str(args.score_thresh),
                "--topk",
                "100",
                "--gpus",
                args.gpus,
                "--arch",
                args.arch,
                "--save-viz",
            ],
        )
        print("Epoch {} visualization saved to {}.".format(target_epoch, epoch_output_dir), flush=True)

    manifest = {
        "raw_root": str(raw_root),
        "stage1_ann_dir": str(stage1_ann_dir),
        "margin_ann_dir": str(margin_ann_dir),
        "crop_image_root": str(crop_image_root),
        "pretrain": str(pretrain),
        "save_dir": str(save_dir),
        "viz_root": str(viz_root),
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "input_res": args.input_res,
        "lr": args.lr,
        "lr_step": lr_step,
        "gpus": args.gpus,
        "arch": args.arch,
        "margins": {
            "left": args.left_margin,
            "right": args.right_margin,
            "top": args.top_margin,
            "bottom": args.bottom_margin,
        },
        "visualization_image_list": str(vis_list),
        "score_thresh": args.score_thresh,
    }
    (viz_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Training manifest saved to {}.".format(viz_root / "manifest.json"), flush=True)


if __name__ == "__main__":
    main()
