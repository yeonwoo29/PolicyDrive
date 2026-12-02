#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Format and evaluate multiple checkpoints on a nuScenes subset.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, nargs="+", required=True)
    parser.add_argument("--checkpoint-suffix", type=str, default="_ema.pth")
    return parser.parse_args()


def run_command(command, cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(command)}")


def main():
    args = parse_args()
    repo_root = args.work_dir.parent.parent
    python_exe = sys.executable
    rows = []

    for epoch in args.epochs:
        checkpoint = args.work_dir / f"epoch_{epoch}{args.checkpoint_suffix}"
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        out_dir = args.work_dir / f"eval_epoch{epoch}"
        formatted_dir = out_dir / "formatted"
        subset_eval_dir = out_dir / "subset_eval"
        result_json = formatted_dir / "pts_bbox" / "results_nusc.json"

        run_command(
            [
                python_exe,
                "tools/test.py",
                str(args.config),
                str(checkpoint),
                "--format-only",
                "--eval-options",
                f"jsonfile_prefix={formatted_dir.as_posix()}",
            ],
            cwd=repo_root,
            log_path=out_dir / "test_format.log",
        )
        run_command(
            [
                python_exe,
                "tools/eval_nuscenes_subset.py",
                "--result-path",
                str(result_json),
                "--output-dir",
                str(subset_eval_dir),
            ],
            cwd=repo_root,
            log_path=out_dir / "subset_eval.log",
        )

        summary = json.loads((subset_eval_dir / "metrics_summary.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "epoch": epoch,
                "mAP": summary["mean_ap"],
                "NDS": summary["nd_score"],
                "mATE": summary["tp_errors"]["trans_err"],
                "mASE": summary["tp_errors"]["scale_err"],
                "mAOE": summary["tp_errors"]["orient_err"],
                "mAVE": summary["tp_errors"]["vel_err"],
                "mAAE": summary["tp_errors"]["attr_err"],
            }
        )

    summary_path = args.work_dir / "epoch_metrics_summary.json"
    summary_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
