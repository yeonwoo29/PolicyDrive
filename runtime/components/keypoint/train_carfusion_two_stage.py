from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from handoff_common import DEFAULT_WEIGHTS_DIR, REPO_ROOT, resolve_path


DEFAULT_RAW_ROOT = Path(r"D:\data\carfusion")
DEFAULT_ANN_DIR = REPO_ROOT / "annotations" / "carfusion_kpbox"
DEFAULT_CROP_IMAGE_ROOT = Path(r"D:\data\carfusion_kpbox_crops") / "images"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare raw CarFusion data, train stage-1 ctdet and stage-2 multi_pose in 5-epoch chunks, "
            "and save 200-image visualization snapshots every chunk."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--ann-dir", type=Path, default=DEFAULT_ANN_DIR)
    parser.add_argument("--crop-image-root", type=Path, default=DEFAULT_CROP_IMAGE_ROOT)
    parser.add_argument("--pretrain", type=Path, default=DEFAULT_WEIGHTS_DIR / "model_best.pth")
    parser.add_argument("--bbox-save-dir", type=Path, default=REPO_ROOT / "outputs" / "carfusion_kpbox_ctdet")
    parser.add_argument("--keypoint-save-dir", type=Path, default=REPO_ROOT / "outputs" / "carfusion_kpbox_crop_hp")
    parser.add_argument("--viz-root", type=Path, default=REPO_ROOT / "outputs" / "carfusion_two_stage_viz")
    parser.add_argument("--bbox-total-epochs", type=int, default=25)
    parser.add_argument("--keypoint-total-epochs", type=int, default=25)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--bbox-batch-size", type=int, default=4)
    parser.add_argument("--keypoint-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--input-res", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.25e-4)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--padding-ratio", type=float, default=0.05)
    parser.add_argument("--min-side", type=float, default=16.0)
    parser.add_argument("--vis-count", type=int, default=200)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--use-tqdm", action="store_true")
    parser.add_argument("--stage1-score-thresh", type=float, default=0.1)
    parser.add_argument("--stage2-score-thresh", type=float, default=0.1)
    parser.add_argument("--crop-margin", type=float, default=0.0)
    return parser.parse_args()


def run_script(script_name: str, extra_args: list[str]) -> None:
    command = [sys.executable, str(REPO_ROOT / script_name), *extra_args]
    subprocess.run(command, cwd=str(REPO_ROOT), check=True)


def compute_lr_step(total_epochs: int) -> str:
    if total_epochs <= 2:
        return "1"
    candidates = sorted({
        max(1, min(total_epochs - 1, int(round(total_epochs * 0.6)))),
        max(1, min(total_epochs - 1, int(round(total_epochs * 0.8)))),
    })
    if not candidates:
        candidates = [max(1, total_epochs - 1)]
    return ",".join(str(step) for step in candidates)


def chunk_targets(total_epochs: int, chunk_size: int) -> list[int]:
    targets = []
    epoch = chunk_size
    while epoch < total_epochs:
        targets.append(epoch)
        epoch += chunk_size
    targets.append(total_epochs)
    return targets


def load_last_epoch(save_dir: Path) -> int:
    state_path = save_dir / "training_state.json"
    if not state_path.exists():
        return 0
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return 0
    return int(payload.get("last_epoch", 0))


def ensure_prepared(args) -> Path:
    ann_dir = resolve_path(args.ann_dir)
    crop_image_root = resolve_path(args.crop_image_root)
    required = [
        ann_dir / "carfusion_kpbox_ctdet_train.json",
        ann_dir / "carfusion_kpbox_ctdet_val.json",
        ann_dir / "carfusion_kpbox_crop_hp_train.json",
        ann_dir / "carfusion_kpbox_crop_hp_val.json",
        ann_dir / "carfusion_kpbox_vis200.txt",
    ]
    if args.rebuild_data or any(not path.exists() for path in required) or not crop_image_root.exists():
        prepare_args = [
            "--raw-root",
            str(resolve_path(args.raw_root)),
            "--ann-dir",
            str(ann_dir),
            "--crop-image-root",
            str(crop_image_root),
            "--padding-ratio",
            str(args.padding_ratio),
            "--min-side",
            str(args.min_side),
            "--vis-count",
            str(args.vis_count),
        ]
        if args.rebuild_data:
            prepare_args.append("--overwrite-crops")
        run_script("prepare_carfusion_two_stage.py", prepare_args)
    return ann_dir / "carfusion_kpbox_vis200.txt"


def checkpoint_for_epoch(save_dir: Path, epoch: int) -> Path:
    candidate = save_dir / f"model_{epoch}.pth"
    if candidate.exists():
        return candidate
    return save_dir / "model_last.pth"


def main():
    args = parse_args()
    raw_root = resolve_path(args.raw_root)
    ann_dir = resolve_path(args.ann_dir)
    crop_image_root = resolve_path(args.crop_image_root)
    pretrain = resolve_path(args.pretrain)
    bbox_save_dir = resolve_path(args.bbox_save_dir)
    keypoint_save_dir = resolve_path(args.keypoint_save_dir)
    viz_root = resolve_path(args.viz_root)
    viz_root.mkdir(parents=True, exist_ok=True)

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root does not exist: {raw_root}")
    if not pretrain.exists():
        raise FileNotFoundError(f"Pretrain checkpoint does not exist: {pretrain}")

    run_script("check_dcn_backend.py", [])

    vis_list = ensure_prepared(args)
    if args.prepare_only:
        return

    bbox_targets = chunk_targets(args.bbox_total_epochs, args.chunk_size)
    for target_epoch in bbox_targets:
        last_epoch = load_last_epoch(bbox_save_dir)
        if last_epoch >= target_epoch and (bbox_save_dir / "model_best.pth").exists():
            continue
        if last_epoch < target_epoch:
            bbox_lr_step = compute_lr_step(args.bbox_total_epochs)
            train_args = [
                "--image-root",
                str(raw_root),
                "--ann-dir",
                str(ann_dir),
                "--save-dir",
                str(bbox_save_dir),
                "--gpus",
                args.gpus,
                "--arch",
                args.arch,
                "--input-res",
                str(args.input_res),
                "--batch-size",
                str(args.bbox_batch_size),
                "--num-epochs",
                str(target_epoch),
                "--num-workers",
                str(args.num_workers),
                "--lr",
                str(args.lr),
                "--lr-step",
                bbox_lr_step,
                "--val-intervals",
                "1",
                "--print-iter",
                "50",
                "--save-all",
            ]
            if args.use_tqdm:
                train_args.append("--use-tqdm")
            if last_epoch > 0 and (bbox_save_dir / "model_last.pth").exists():
                train_args.append("--resume")
            else:
                train_args.extend(["--load-model", str(pretrain)])
            run_script("train_carfusion_kpbox_ctdet.py", train_args)

        bbox_checkpoint = checkpoint_for_epoch(bbox_save_dir, target_epoch)
        run_script(
            "infer_fullframes_ctdet.py",
            [
                "--image-root",
                str(raw_root),
                "--image-list",
                str(vis_list),
                "--checkpoint",
                str(bbox_checkpoint),
                "--output-dir",
                str(viz_root / f"stage1_epoch_{target_epoch:03d}"),
                "--score-thresh",
                str(args.stage1_score_thresh),
                "--topk",
                "100",
                "--gpus",
                args.gpus,
                "--arch",
                args.arch,
                "--save-viz",
            ],
        )

    bbox_infer_checkpoint = bbox_save_dir / "model_best.pth"
    if not bbox_infer_checkpoint.exists():
        bbox_infer_checkpoint = checkpoint_for_epoch(bbox_save_dir, bbox_targets[-1])

    keypoint_targets = chunk_targets(args.keypoint_total_epochs, args.chunk_size)
    for target_epoch in keypoint_targets:
        last_epoch = load_last_epoch(keypoint_save_dir)
        if last_epoch >= target_epoch and (keypoint_save_dir / "model_best.pth").exists():
            continue
        if last_epoch < target_epoch:
            keypoint_lr_step = compute_lr_step(args.keypoint_total_epochs)
            train_args = [
                "--image-root",
                str(crop_image_root),
                "--ann-dir",
                str(ann_dir),
                "--save-dir",
                str(keypoint_save_dir),
                "--gpus",
                args.gpus,
                "--arch",
                args.arch,
                "--input-res",
                str(args.input_res),
                "--batch-size",
                str(args.keypoint_batch_size),
                "--num-epochs",
                str(target_epoch),
                "--num-workers",
                str(args.num_workers),
                "--lr",
                str(args.lr),
                "--lr-step",
                keypoint_lr_step,
                "--val-intervals",
                "1",
                "--print-iter",
                "50",
                "--save-all",
            ]
            if args.use_tqdm:
                train_args.append("--use-tqdm")
            if last_epoch > 0 and (keypoint_save_dir / "model_last.pth").exists():
                train_args.append("--resume")
            else:
                train_args.extend(["--load-model", str(pretrain)])
            run_script("train_carfusion_kpbox_crop_hp.py", train_args)

        keypoint_checkpoint = checkpoint_for_epoch(keypoint_save_dir, target_epoch)
        run_script(
            "infer_crops_two_stage.py",
            [
                "--image-root",
                str(raw_root),
                "--image-list",
                str(vis_list),
                "--bbox-checkpoint",
                str(bbox_infer_checkpoint),
                "--keypoint-checkpoint",
                str(keypoint_checkpoint),
                "--output-dir",
                str(viz_root / f"stage2_epoch_{target_epoch:03d}"),
                "--topk",
                "100",
                "--gpus",
                args.gpus,
                "--arch",
                args.arch,
                "--crop-margin",
                str(args.crop_margin),
                "--stage1-score-thresh",
                str(args.stage1_score_thresh),
                "--stage2-score-thresh",
                str(args.stage2_score_thresh),
                "--save-viz",
            ],
        )

    manifest = {
        "raw_root": str(raw_root),
        "ann_dir": str(ann_dir),
        "crop_image_root": str(crop_image_root),
        "pretrain": str(pretrain),
        "bbox_save_dir": str(bbox_save_dir),
        "keypoint_save_dir": str(keypoint_save_dir),
        "viz_root": str(viz_root),
        "bbox_total_epochs": args.bbox_total_epochs,
        "keypoint_total_epochs": args.keypoint_total_epochs,
        "chunk_size": args.chunk_size,
        "visualization_image_list": str(vis_list),
    }
    (viz_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
