from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from handoff_common import resolve_path  # noqa: E402


DEFAULT_DETECTOR_INIT = REPO_ROOT / "outputs" / "carfusion_kpbox_ctdet" / "model_best.pth"
DEFAULT_KEYPOINT_INIT_CANDIDATES = [
    REPO_ROOT / "outputs" / "carfusion_kpbox_margin_crop_hp_l10_r10_t10_b20" / "model_best.pth",
    REPO_ROOT / "weights" / "model_best.pth",
]


def parse_args():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_exp_name = f"carfusion_nusc_bbox_to_kp_{timestamp}"
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end runner for mixed CarFusion+nuScenes ctdet training, evaluation, "
            "detector-based CarFusion crop generation, and crop-based CarFusion multi_pose training."
        )
    )
    parser.add_argument("--exp-name", default=default_exp_name)
    parser.add_argument("--raw-data-root", type=Path, default=Path("/data"))
    parser.add_argument("--carfusion-raw-root", type=Path, default=Path("/data/carfusion"))
    parser.add_argument("--carfusion-stage1-ann-dir", type=Path, default=REPO_ROOT / "annotations" / "carfusion_kpbox")
    parser.add_argument("--nuscenes-manifest", type=Path, default=Path("/data/nuscene/exports/vehicle_crops_trainval_6view_manifest.jsonl"))
    parser.add_argument("--detector-init", type=Path, default=DEFAULT_DETECTOR_INIT)
    parser.add_argument("--keypoint-init", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--annotation-root", type=Path, default=REPO_ROOT / "annotations")
    parser.add_argument("--crop-root", type=Path, default=Path("/data/carfusion_detector_crops"))
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--arch", default="dla_34")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--detector-batch-size", type=int, default=4)
    parser.add_argument("--keypoint-batch-size", type=int, default=4)
    parser.add_argument("--input-res", type=int, default=512)
    parser.add_argument("--detector-epochs", type=int, default=1)
    parser.add_argument("--keypoint-epochs", type=int, default=1)
    parser.add_argument("--detector-val-intervals", type=int, default=1)
    parser.add_argument("--keypoint-val-intervals", type=int, default=1)
    parser.add_argument("--detector-early-stop-patience", type=int, default=-1)
    parser.add_argument("--keypoint-early-stop-patience", type=int, default=-1)
    parser.add_argument("--detector-early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--keypoint-early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--detector-lr", type=float, default=1.25e-4)
    parser.add_argument("--keypoint-lr", type=float, default=1.25e-4)
    parser.add_argument("--detector-flip", type=float, default=0.5)
    parser.add_argument("--keypoint-flip", type=float, default=0.5)
    parser.add_argument("--crop-score-thresh", type=float, default=0.05)
    parser.add_argument("--crop-match-iou-thresh", type=float, default=0.3)
    parser.add_argument("--crop-expand-left", type=float, default=0.1)
    parser.add_argument("--crop-expand-right", type=float, default=0.1)
    parser.add_argument("--crop-expand-top", type=float, default=0.1)
    parser.add_argument("--crop-expand-bottom", type=float, default=0.1)
    parser.add_argument("--allow-gt-fallback", action="store_true")
    parser.add_argument("--max-carfusion-train-images", type=int, default=-1)
    parser.add_argument("--max-carfusion-val-images", type=int, default=-1)
    parser.add_argument("--max-nuscenes-train-images", type=int, default=-1)
    parser.add_argument("--max-nuscenes-val-images", type=int, default=-1)
    parser.add_argument("--max-crop-train-images", type=int, default=-1)
    parser.add_argument("--max-crop-val-images", type=int, default=-1)
    parser.add_argument("--save-all", action="store_true")
    parser.add_argument("--use-tqdm", action="store_true")
    return parser.parse_args()


def ensure_dir(path: Path | str) -> Path:
    directory = resolve_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def pick_default_keypoint_init() -> Path | None:
    for candidate in DEFAULT_KEYPOINT_INIT_CANDIDATES:
        candidate = resolve_path(candidate)
        if candidate.exists():
            return candidate
    return None


def compute_lr_step(num_epochs: int) -> str:
    if num_epochs <= 1:
        return "1"
    if num_epochs == 2:
        return "1"
    steps = sorted(
        {
            max(1, min(num_epochs - 1, int(round(num_epochs * 0.6)))),
            max(1, min(num_epochs - 1, int(round(num_epochs * 0.8)))),
        }
    )
    return ",".join(str(step) for step in steps)


def run_command(command: list[str], cwd: Path, executed_commands: list[str]) -> None:
    executed_commands.append(f"(cd {cwd} && {shlex.join(command)})")
    subprocess.run(command, cwd=str(cwd), check=True)


def choose_checkpoint(save_dir: Path) -> Path:
    best_path = save_dir / "model_best.pth"
    if best_path.exists():
        return best_path
    last_path = save_dir / "model_last.pth"
    if last_path.exists():
        return last_path
    raise FileNotFoundError(f"No checkpoint found in {save_dir}")


def load_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    args = parse_args()
    raw_data_root = resolve_path(args.raw_data_root)
    carfusion_raw_root = resolve_path(args.carfusion_raw_root)
    carfusion_stage1_ann_dir = resolve_path(args.carfusion_stage1_ann_dir)
    nuscenes_manifest = resolve_path(args.nuscenes_manifest)
    detector_init = resolve_path(args.detector_init)
    keypoint_init = resolve_path(args.keypoint_init) if args.keypoint_init else pick_default_keypoint_init()

    if not raw_data_root.exists():
        raise FileNotFoundError(f"Raw data root does not exist: {raw_data_root}")
    if not carfusion_raw_root.exists():
        raise FileNotFoundError(f"CarFusion raw root does not exist: {carfusion_raw_root}")
    if not carfusion_stage1_ann_dir.exists():
        raise FileNotFoundError(f"CarFusion stage-1 ann dir does not exist: {carfusion_stage1_ann_dir}")
    if not nuscenes_manifest.exists():
        raise FileNotFoundError(f"nuScenes manifest does not exist: {nuscenes_manifest}")
    if not detector_init.exists():
        raise FileNotFoundError(f"Detector init checkpoint does not exist: {detector_init}")

    output_root = ensure_dir(args.output_root)
    annotation_root = ensure_dir(args.annotation_root)
    crop_root = ensure_dir(args.crop_root)

    ann_dir = ensure_dir(annotation_root / args.exp_name)
    detector_save_dir = ensure_dir(output_root / f"{args.exp_name}_ctdet")
    keypoint_save_dir = ensure_dir(output_root / f"{args.exp_name}_multi_pose")
    run_artifact_dir = ensure_dir(output_root / args.exp_name)
    crop_image_root = ensure_dir(crop_root / args.exp_name / "images")
    eval_mixed_dir = ensure_dir(run_artifact_dir / "eval_mixed")
    eval_carfusion_dir = ensure_dir(run_artifact_dir / "eval_carfusion")

    executed_commands: list[str] = []

    merge_command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "build_carfusion_nusc_ctdet_annotations.py"),
        "--carfusion-ann-dir",
        str(carfusion_stage1_ann_dir),
        "--nuscenes-manifest",
        str(nuscenes_manifest),
        "--output-ann-dir",
        str(ann_dir),
        "--max-carfusion-train-images",
        str(args.max_carfusion_train_images),
        "--max-carfusion-val-images",
        str(args.max_carfusion_val_images),
        "--max-nuscenes-train-images",
        str(args.max_nuscenes_train_images),
        "--max-nuscenes-val-images",
        str(args.max_nuscenes_val_images),
    ]
    run_command(merge_command, cwd=REPO_ROOT, executed_commands=executed_commands)

    detector_train_command = [
        sys.executable,
        str(REPO_ROOT / "train_carfusion_kpbox_ctdet.py"),
        "--image-root",
        str(raw_data_root),
        "--ann-dir",
        str(ann_dir),
        "--save-dir",
        str(detector_save_dir),
        "--load-model",
        str(detector_init),
        "--gpus",
        args.gpus,
        "--arch",
        args.arch,
        "--input-res",
        str(args.input_res),
        "--batch-size",
        str(args.detector_batch_size),
        "--num-epochs",
        str(args.detector_epochs),
        "--num-workers",
        str(args.num_workers),
        "--lr",
        str(args.detector_lr),
        "--lr-step",
        compute_lr_step(args.detector_epochs),
        "--val-intervals",
        str(args.detector_val_intervals),
        "--print-iter",
        "50",
        "--flip",
        str(args.detector_flip),
        "--early-stop-patience",
        str(args.detector_early_stop_patience),
        "--early-stop-min-delta",
        str(args.detector_early_stop_min_delta),
    ]
    if args.use_tqdm:
        detector_train_command.append("--use-tqdm")
    if args.save_all:
        detector_train_command.append("--save-all")
    run_command(detector_train_command, cwd=REPO_ROOT, executed_commands=executed_commands)

    detector_checkpoint = choose_checkpoint(detector_save_dir)

    eval_mixed_command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_carfusion_ctdet.py"),
        "--ann-dir",
        str(ann_dir),
        "--image-root",
        str(raw_data_root),
        "--checkpoint",
        str(detector_checkpoint),
        "--output-dir",
        str(eval_mixed_dir),
        "--gpus",
        args.gpus,
        "--arch",
        args.arch,
    ]
    run_command(eval_mixed_command, cwd=REPO_ROOT, executed_commands=executed_commands)

    eval_carfusion_command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_carfusion_ctdet.py"),
        "--ann-dir",
        str(carfusion_stage1_ann_dir),
        "--image-root",
        str(carfusion_raw_root),
        "--checkpoint",
        str(detector_checkpoint),
        "--output-dir",
        str(eval_carfusion_dir),
        "--gpus",
        args.gpus,
        "--arch",
        args.arch,
    ]
    run_command(eval_carfusion_command, cwd=REPO_ROOT, executed_commands=executed_commands)

    crop_command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "build_carfusion_detector_crops.py"),
        "--raw-root",
        str(carfusion_raw_root),
        "--stage1-ann-dir",
        str(carfusion_stage1_ann_dir),
        "--output-ann-dir",
        str(ann_dir),
        "--crop-image-root",
        str(crop_image_root),
        "--checkpoint",
        str(detector_checkpoint),
        "--gpus",
        args.gpus,
        "--arch",
        args.arch,
        "--score-thresh",
        str(args.crop_score_thresh),
        "--match-iou-thresh",
        str(args.crop_match_iou_thresh),
        "--expand-left",
        str(args.crop_expand_left),
        "--expand-right",
        str(args.crop_expand_right),
        "--expand-top",
        str(args.crop_expand_top),
        "--expand-bottom",
        str(args.crop_expand_bottom),
        "--max-train-images",
        str(args.max_crop_train_images),
        "--max-val-images",
        str(args.max_crop_val_images),
    ]
    if args.allow_gt_fallback:
        crop_command.append("--allow-gt-fallback")
    run_command(crop_command, cwd=REPO_ROOT, executed_commands=executed_commands)

    if keypoint_init is None:
        raise FileNotFoundError("No keypoint init checkpoint was found. Pass --keypoint-init explicitly.")
    if not keypoint_init.exists():
        raise FileNotFoundError(f"Keypoint init checkpoint does not exist: {keypoint_init}")

    keypoint_train_command = [
        sys.executable,
        str(REPO_ROOT / "train_carfusion_kpbox_crop_hp.py"),
        "--image-root",
        str(crop_image_root),
        "--ann-dir",
        str(ann_dir),
        "--save-dir",
        str(keypoint_save_dir),
        "--load-model",
        str(keypoint_init),
        "--gpus",
        args.gpus,
        "--arch",
        args.arch,
        "--input-res",
        str(args.input_res),
        "--batch-size",
        str(args.keypoint_batch_size),
        "--num-epochs",
        str(args.keypoint_epochs),
        "--num-workers",
        str(args.num_workers),
        "--lr",
        str(args.keypoint_lr),
        "--lr-step",
        compute_lr_step(args.keypoint_epochs),
        "--val-intervals",
        str(args.keypoint_val_intervals),
        "--print-iter",
        "50",
        "--flip",
        str(args.keypoint_flip),
        "--early-stop-patience",
        str(args.keypoint_early_stop_patience),
        "--early-stop-min-delta",
        str(args.keypoint_early_stop_min_delta),
    ]
    if args.use_tqdm:
        keypoint_train_command.append("--use-tqdm")
    if args.save_all:
        keypoint_train_command.append("--save-all")
    run_command(keypoint_train_command, cwd=REPO_ROOT, executed_commands=executed_commands)

    keypoint_checkpoint = choose_checkpoint(keypoint_save_dir)
    report = {
        "exp_name": args.exp_name,
        "created_paths": {
            "annotation_dir": str(ann_dir),
            "detector_save_dir": str(detector_save_dir),
            "keypoint_save_dir": str(keypoint_save_dir),
            "crop_image_root": str(crop_image_root),
            "eval_mixed_dir": str(eval_mixed_dir),
            "eval_carfusion_dir": str(eval_carfusion_dir),
        },
        "init_checkpoints": {
            "detector_init": str(detector_init),
            "keypoint_init": str(keypoint_init),
        },
        "final_checkpoints": {
            "detector": str(detector_checkpoint),
            "keypoint": str(keypoint_checkpoint),
        },
        "metrics": {
            "mixed_val": load_json_if_exists(eval_mixed_dir / "metrics.json"),
            "carfusion_val": load_json_if_exists(eval_carfusion_dir / "metrics.json"),
        },
        "crop_outputs": {
            "crop_image_root": str(crop_image_root),
            "manifest_train": str(ann_dir / "carfusion_detector_crop_manifest_train.json"),
            "manifest_val": str(ann_dir / "carfusion_detector_crop_manifest_val.json"),
            "summary": load_json_if_exists(ann_dir / "carfusion_detector_crop_summary.json"),
        },
        "executed_commands": executed_commands,
        "limits": {
            "max_carfusion_train_images": args.max_carfusion_train_images,
            "max_carfusion_val_images": args.max_carfusion_val_images,
            "max_nuscenes_train_images": args.max_nuscenes_train_images,
            "max_nuscenes_val_images": args.max_nuscenes_val_images,
            "max_crop_train_images": args.max_crop_train_images,
            "max_crop_val_images": args.max_crop_val_images,
        },
    }
    report_path = run_artifact_dir / "pipeline_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
